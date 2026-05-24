import os
import pickle
import numpy as np
import cv2
import yaml
import pymysql
from datetime import datetime
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from flask import (Flask, render_template, request, redirect,
                   url_for, flash, session, jsonify)
from flask_mail import Mail, Message
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image as keras_image

# ── Load configuration ────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_PATH = os.path.join(BASE_DIR, 'config', 'config.yaml')

with open(CONFIG_PATH, 'r') as f:
    config = yaml.safe_load(f)

# ── Flask app setup ───────────────────────────────────────────────────────────
app = Flask(__name__,
            template_folder='templates',
            static_folder='static')

app.secret_key = config['flask']['secret_key']
app.config['MAX_CONTENT_LENGTH'] = config['flask']['max_content_length']

UPLOAD_FOLDER      = os.path.join(BASE_DIR, config['flask']['upload_folder'])
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# ── Mail setup ────────────────────────────────────────────────────────────────
app.config['MAIL_SERVER']         = config['email']['server']
app.config['MAIL_PORT']           = config['email']['port']
app.config['MAIL_USE_TLS']        = True
app.config['MAIL_USERNAME']       = config['email']['username']
app.config['MAIL_PASSWORD']       = config['email']['password']
app.config['MAIL_DEFAULT_SENDER'] = config['email']['sender']
mail = Mail(app)

# ── Database connection ───────────────────────────────────────────────────────
def get_db():
    return pymysql.connect(
        host       = config['database']['host'],
        port       = config['database']['port'],
        user       = config['database']['user'],
        password   = config['database']['password'],
        database   = config['database']['name'],
        cursorclass= pymysql.cursors.DictCursor
    )

# ── Load ML models ────────────────────────────────────────────────────────────
print("Loading ML models...")
MODEL_PATH = os.path.join(BASE_DIR, config['model']['hybrid_model_path'])
nlp_model  = SentenceTransformer(config['model']['nlp_model'])
cv_model   = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')
NLP_WEIGHT = config['model']['nlp_weight']
CV_WEIGHT  = config['model']['cv_weight']
THRESHOLD  = config['model']['threshold']

with open(MODEL_PATH, 'rb') as f:
    model_package = pickle.load(f)

print("✅ Models loaded!")

# ── Helper functions ──────────────────────────────────────────────────────────
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_nlp_embedding(text):
    return nlp_model.encode([text])[0]

def get_cv_embedding(img_path):
    try:
        img       = keras_image.load_img(img_path, target_size=(224, 224))
        img_array = keras_image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        return cv_model.predict(img_array, verbose=0)[0]
    except Exception as e:
        print(f"Error extracting CV features: {e}")
        return None

def get_admin_emails():
    db = get_db()
    try:
        with db.cursor() as cursor:
            cursor.execute("SELECT email, full_name FROM users WHERE role='admin'")
            return cursor.fetchall()
    finally:
        db.close()

def get_dominant_color_name(img_path):
    COLOR_MAP = {
        "red":    ([150,50,50],   [255,100,100]),
        "orange": ([180,100,50],  [255,165,80]),
        "yellow": ([180,180,50],  [255,255,100]),
        "green":  ([30,100,30],   [100,200,100]),
        "blue":   ([30,50,100],   [100,150,255]),
        "purple": ([100,30,100],  [180,80,180]),
        "pink":   ([200,100,150], [255,180,210]),
        "brown":  ([80,40,20],    [160,100,60]),
        "grey":   ([100,100,100], [180,180,180]),
        "white":  ([200,200,200], [255,255,255]),
        "black":  ([0,0,0],       [60,60,60]),
        "navy":   ([0,0,80],      [30,30,130]),
    }
    try:
        from sklearn.cluster import KMeans
        from collections import Counter
        img = cv2.imread(img_path)
        if img is None:
            return "unknown"
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (100, 100))
        pixels = img.reshape(-1, 3).astype(np.float32)
        kmeans = KMeans(n_clusters=3, n_init=5, random_state=42)
        kmeans.fit(pixels)
        counts   = Counter(kmeans.labels_)
        dominant = kmeans.cluster_centers_[counts.most_common(1)[0][0]]
        best_color    = "unknown"
        best_distance = float("inf")
        for color_name, (low, high) in COLOR_MAP.items():
            center   = [(low[i]+high[i])/2 for i in range(3)]
            distance = sum((dominant[i]-center[i])**2 for i in range(3))**0.5
            if distance < best_distance:
                best_distance = distance
                best_color    = color_name
        return best_color
    except Exception:
        return "unknown"

def apply_color_penalty(hybrid_score, lost_color, found_color):
    SIMILAR_COLORS = {
        "black": ["navy", "grey"],
        "navy":  ["black", "blue"],
        "grey":  ["black", "white"],
        "white": ["grey"],
        "blue":  ["navy", "purple"],
    }
    if lost_color == "unknown" or found_color == "unknown":
        return hybrid_score
    if lost_color == found_color:
        return hybrid_score
    if found_color in SIMILAR_COLORS.get(lost_color, []):
        penalty = 0.05
    else:
        penalty = 0.15
    return max(0, hybrid_score - penalty)

def find_matches(new_description, new_img_path, search_in='found'):
    db = get_db()
    matches = []
    try:
        with db.cursor() as cursor:
            table = 'found_items' if search_in == 'found' else 'lost_items'
            cursor.execute(f"SELECT * FROM {table} WHERE status='unmatched'")
            items = cursor.fetchall()

        if not items:
            return []

        new_nlp   = get_nlp_embedding(new_description)
        new_cv    = get_cv_embedding(new_img_path) if new_img_path else None
        new_color = get_dominant_color_name(new_img_path) if new_img_path else "unknown"

        for item in items:
            item_nlp  = get_nlp_embedding(item['description'])
            nlp_score = float(cosine_similarity([new_nlp], [item_nlp])[0][0])

            cv_score   = 0.0
            item_color = "unknown"
            if new_cv is not None and item['image_path']:
                full_path  = os.path.join(BASE_DIR, item['image_path'])
                item_cv    = get_cv_embedding(full_path)
                item_color = get_dominant_color_name(full_path)
                if item_cv is not None:
                    cv_score = float(cosine_similarity([new_cv], [item_cv])[0][0])

            hybrid_score = (NLP_WEIGHT * nlp_score) + (CV_WEIGHT * cv_score)
            hybrid_score = apply_color_penalty(hybrid_score, new_color, item_color)

            if hybrid_score >= THRESHOLD:
                matches.append({
                    'item'        : item,
                    'nlp_score'   : round(nlp_score, 4),
                    'cv_score'    : round(cv_score, 4),
                    'hybrid_score': round(hybrid_score, 4),
                    'lost_color'  : new_color,
                    'found_color' : item_color
                })

        matches.sort(key=lambda x: x['hybrid_score'], reverse=True)
    finally:
        db.close()

    return matches

# ── Email functions ───────────────────────────────────────────────────────────
def notify_admin_lost_item(student_name, student_email, student_phone,
                            student_id, item_name, category,
                            description, colour, location, date_lost, img_path):
    admins = get_admin_emails()
    if not admins:
        return

    img_html = ""
    if img_path:
        full_url = f"http://localhost:5000/uploaded/{img_path.replace(os.sep, '/')}"
        img_html = f'<br><img src="{full_url}" alt="Lost item" style="max-width:300px; border-radius:10px; margin-top:10px;">'

    for admin in admins:
        try:
            msg = Message(
                subject=f"MSU Lost & Found — New Lost Item Report: {item_name}",
                recipients=[admin['email']]
            )
            msg.html = f"""
            <div style="font-family:Arial,sans-serif; max-width:600px; margin:0 auto;">
                <div style="background:#003366; color:white; padding:20px; text-align:center;">
                    <h1>MSU Lost & Found System</h1>
                    <p>A student has reported a lost item</p>
                </div>
                <div style="padding:30px; background:#f9f9f9;">
                    <h2 style="color:#003366;">Student Details</h2>
                    <table style="width:100%; border-collapse:collapse; margin-bottom:20px;">
                        <tr><td style="padding:8px; font-weight:bold; width:40%;">Full Name</td>
                            <td style="padding:8px;">{student_name}</td></tr>
                        <tr style="background:#eee;"><td style="padding:8px; font-weight:bold;">Email</td>
                            <td style="padding:8px;">{student_email}</td></tr>
                        <tr><td style="padding:8px; font-weight:bold;">Phone</td>
                            <td style="padding:8px;">{student_phone or 'Not provided'}</td></tr>
                        <tr style="background:#eee;"><td style="padding:8px; font-weight:bold;">Student ID</td>
                            <td style="padding:8px;">{student_id or 'Not provided'}</td></tr>
                    </table>
                    <h2 style="color:#003366;">Lost Item Details</h2>
                    <table style="width:100%; border-collapse:collapse;">
                        <tr><td style="padding:8px; font-weight:bold; width:40%;">Item Name</td>
                            <td style="padding:8px;">{item_name}</td></tr>
                        <tr style="background:#eee;"><td style="padding:8px; font-weight:bold;">Category</td>
                            <td style="padding:8px;">{category}</td></tr>
                        <tr><td style="padding:8px; font-weight:bold;">Colour</td>
                            <td style="padding:8px;">{colour or 'Not specified'}</td></tr>
                        <tr style="background:#eee;"><td style="padding:8px; font-weight:bold;">Description</td>
                            <td style="padding:8px;">{description}</td></tr>
                        <tr><td style="padding:8px; font-weight:bold;">Location Lost</td>
                            <td style="padding:8px;">{location or 'Not specified'}</td></tr>
                        <tr style="background:#eee;"><td style="padding:8px; font-weight:bold;">Date Lost</td>
                            <td style="padding:8px;">{date_lost or 'Not specified'}</td></tr>
                    </table>
                    <p style="margin-top:12px;"><strong>Item Photo:</strong>{img_html}</p>
                    <div style="margin-top:24px; text-align:center;">
                        <a href="http://localhost:5000/admin"
                           style="background:#003366; color:white; padding:12px 30px;
                                  text-decoration:none; border-radius:5px;">
                            Go to Admin Dashboard
                        </a>
                    </div>
                </div>
                <div style="background:#003366; color:white; padding:10px; text-align:center;">
                    <small>MSU Lost & Found System — Midlands State University</small>
                </div>
            </div>
            """
            mail.send(msg)
            print(f"✅ Admin notified: {admin['email']}")
        except Exception as e:
            print(f"❌ Admin email error: {e}")


def send_match_notification(user_email, user_name, lost_item, found_item, hybrid_score):
    try:
        msg = Message(
            subject="MSU Lost & Found — Match Found for Your Lost Item!",
            recipients=[user_email]
        )
        msg.html = f"""
        <div style="font-family:Arial,sans-serif; max-width:600px; margin:0 auto;">
            <div style="background:#003366; color:white; padding:20px; text-align:center;">
                <h1>MSU Lost & Found System</h1>
                <p>Great news! A match has been found!</p>
            </div>
            <div style="padding:30px; background:#f9f9f9;">
                <p>Dear <strong>{user_name}</strong>,</p>
                <p>Our system has found a potential match for your lost item.</p>
                <table style="width:100%; border-collapse:collapse; margin:20px 0;">
                    <tr style="background:#003366; color:white;">
                        <th style="padding:10px;">Your Lost Item</th>
                        <th style="padding:10px;">Matched Found Item</th>
                    </tr>
                    <tr>
                        <td style="padding:10px; border:1px solid #ddd;">
                            <strong>{lost_item['item_name']}</strong><br>
                            <small>{lost_item['description']}</small>
                        </td>
                        <td style="padding:10px; border:1px solid #ddd;">
                            <strong>{found_item['item_name']}</strong><br>
                            <small>{found_item['description']}</small>
                        </td>
                    </tr>
                </table>
                <p><strong>Match Confidence:</strong> {hybrid_score*100:.1f}%</p>
                <p style="color:#888; font-size:0.9rem;">
                    Please log in and submit a claim with proof of ownership.
                    Visit the Lost & Found office after your claim is approved.
                </p>
                <div style="text-align:center; margin-top:20px;">
                    <a href="http://localhost:5000/matches"
                       style="background:#003366; color:white; padding:12px 30px;
                              text-decoration:none; border-radius:5px;">
                        View Match & Claim Item
                    </a>
                </div>
            </div>
            <div style="background:#003366; color:white; padding:10px; text-align:center;">
                <small>MSU Lost & Found System — Midlands State University</small>
            </div>
        </div>
        """
        mail.send(msg)
        print(f"✅ Match notification sent to {user_email}")
        return True
    except Exception as e:
        print(f"❌ Email error: {e}")
        return False


def send_no_match_notification(user_email, user_name, item_name):
    try:
        msg = Message(
            subject="MSU Lost & Found — Item Reported, No Match Yet",
            recipients=[user_email]
        )
        msg.html = f"""
        <div style="font-family:Arial,sans-serif; max-width:600px; margin:0 auto;">
            <div style="background:#003366; color:white; padding:20px; text-align:center;">
                <h1>MSU Lost & Found System</h1>
                <p>Your lost item has been reported</p>
            </div>
            <div style="padding:30px; background:#f9f9f9;">
                <p>Dear <strong>{user_name}</strong>,</p>
                <p>Your lost <strong>{item_name}</strong> has been successfully reported.</p>
                <div style="background:#fff3cd; border-left:4px solid #C9973A;
                            padding:16px; border-radius:8px; margin:20px 0;">
                    <strong>⏳ No match found yet</strong><br><br>
                    Our system searched all currently reported found items
                    but found no match at this time.<br><br>
                    <strong>What happens next:</strong><br>
                    • The Lost & Found office has been notified of your report<br>
                    • You will receive an email immediately when a match is found<br>
                    • If you do not hear from us, it means no matching item has been turned in<br>
                    • You may also visit the Lost & Found office in person
                </div>
            </div>
            <div style="background:#003366; color:white; padding:10px; text-align:center;">
                <small>MSU Lost & Found System — Midlands State University</small>
            </div>
        </div>
        """
        mail.send(msg)
        print(f"✅ No-match notification sent to {user_email}")
        return True
    except Exception as e:
        print(f"❌ Email error: {e}")
        return False


# ── ROUTES ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        full_name  = request.form['full_name']
        email      = request.form['email']
        phone      = request.form['phone']
        student_id = request.form['student_id']
        password   = request.form['password']

        db = get_db()
        try:
            with db.cursor() as cursor:
                cursor.execute("SELECT id FROM users WHERE email=%s", (email,))
                if cursor.fetchone():
                    flash('Email already registered! Please use a different email.', 'danger')
                    return redirect(url_for('register'))

                hashed_pw = generate_password_hash(password)
                cursor.execute("""
                    INSERT INTO users (full_name, email, phone, student_id, password_hash)
                    VALUES (%s,%s,%s,%s,%s)
                """, (full_name, email, phone, student_id, hashed_pw))
                db.commit()
                flash('Registration successful! Please login.', 'success')
                return redirect(url_for('login'))
        finally:
            db.close()

    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email    = request.form['email']
        password = request.form['password']

        db = get_db()
        try:
            with db.cursor() as cursor:
                cursor.execute("SELECT * FROM users WHERE email=%s", (email,))
                user = cursor.fetchone()

            if user and check_password_hash(user['password_hash'], password):
                session['user_id']    = user['id']
                session['user_name']  = user['full_name']
                session['user_email'] = user['email']
                session['role']       = user['role']
                flash(f"Welcome back, {user['full_name']}!", 'success')
                return redirect(url_for('dashboard'))
            else:
                flash('Invalid email or password. Please try again.', 'danger')
        finally:
            db.close()

    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    db = get_db()
    try:
        with db.cursor() as cursor:
            cursor.execute("SELECT COUNT(*) as count FROM lost_items WHERE user_id=%s",
                           (session['user_id'],))
            lost_count = cursor.fetchone()['count']

            cursor.execute("SELECT COUNT(*) as count FROM found_items WHERE user_id=%s",
                           (session['user_id'],))
            found_count = cursor.fetchone()['count']

            cursor.execute("""
                SELECT m.*, l.item_name as lost_name, f.item_name as found_name
                FROM matches m
                JOIN lost_items l  ON m.lost_item_id  = l.id
                JOIN found_items f ON m.found_item_id = f.id
                WHERE l.user_id=%s OR f.user_id=%s
                ORDER BY m.matched_at DESC LIMIT 5
            """, (session['user_id'], session['user_id']))
            recent_matches = cursor.fetchall()
    finally:
        db.close()

    return render_template('dashboard.html',
                           lost_count=lost_count,
                           found_count=found_count,
                           recent_matches=recent_matches)

@app.route('/report_lost', methods=['GET', 'POST'])
def report_lost():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    if request.method == 'POST':
        item_name     = request.form['item_name']
        category      = request.form['category']
        description   = request.form['description']
        colour        = request.form['colour']
        location_lost = request.form['location_lost']
        date_lost     = request.form['date_lost']

        img_path = None
        if 'image' in request.files:
            file = request.files['image']
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                save_dir = os.path.join(UPLOAD_FOLDER, 'lost')
                os.makedirs(save_dir, exist_ok=True)
                full_path = os.path.join(save_dir, filename)
                file.save(full_path)
                img_path = f"data/raw/images/lost/{filename}"

        db = get_db()
        try:
            with db.cursor() as cursor:
                cursor.execute("SELECT * FROM users WHERE id=%s", (session['user_id'],))
                student = cursor.fetchone()

            with db.cursor() as cursor:
                cursor.execute("""
                    INSERT INTO lost_items
                    (user_id, item_name, category, description, colour, image_path, location_lost, date_lost)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                """, (session['user_id'], item_name, category, description,
                      colour, img_path, location_lost, date_lost))
                db.commit()
                lost_id = cursor.lastrowid

            # Notify admin
            notify_admin_lost_item(
                student_name  = student['full_name'],
                student_email = student['email'],
                student_phone = student.get('phone', ''),
                student_id    = student.get('student_id', ''),
                item_name     = item_name,
                category      = category,
                description   = description,
                colour        = colour,
                location      = location_lost,
                date_lost     = date_lost,
                img_path      = img_path
            )

            # Run hybrid matching
            full_img_path = os.path.join(BASE_DIR, img_path) if img_path else None
            matches = find_matches(description, full_img_path, search_in='found')

            if matches:
                best = matches[0]
                with db.cursor() as cursor:
                    cursor.execute("""
                        INSERT INTO matches
                        (lost_item_id, found_item_id, nlp_score, cv_score, hybrid_score)
                        VALUES (%s,%s,%s,%s,%s)
                    """, (lost_id, best['item']['id'],
                          best['nlp_score'], best['cv_score'], best['hybrid_score']))
                    db.commit()

                    cursor.execute("UPDATE lost_items  SET status='matched' WHERE id=%s", (lost_id,))
                    cursor.execute("UPDATE found_items SET status='matched' WHERE id=%s",
                                   (best['item']['id'],))
                    db.commit()

                    cursor.execute("""
                        INSERT INTO notifications (user_id, match_id, message)
                        VALUES (%s,%s,%s)
                    """, (session['user_id'], cursor.lastrowid,
                          f"Match found for your {item_name}!"))
                    db.commit()

                with db.cursor() as cursor:
                    cursor.execute("SELECT * FROM lost_items WHERE id=%s", (lost_id,))
                    lost_item = cursor.fetchone()

                send_match_notification(
                    session['user_email'],
                    session['user_name'],
                    lost_item,
                    best['item'],
                    best['hybrid_score']
                )

                flash(f"✅ Match found with {best['hybrid_score']*100:.1f}% confidence! "
                      f"Check your email and go to Matches to claim your item.", 'success')
            else:
                send_no_match_notification(
                    session['user_email'],
                    session['user_name'],
                    item_name
                )
                flash('📧 Item reported! No match found yet. '
                      'You will receive an email if a match is found. '
                      'The Lost & Found office has been notified.', 'info')

            return redirect(url_for('dashboard'))
        finally:
            db.close()

    return render_template('report_lost.html')

@app.route('/report_found', methods=['GET', 'POST'])
def report_found():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    if request.method == 'POST':
        item_name      = request.form['item_name']
        category       = request.form['category']
        description    = request.form['description']
        colour         = request.form['colour']
        location_found = request.form['location_found']
        date_found     = request.form['date_found']

        img_path = None
        if 'image' in request.files:
            file = request.files['image']
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                save_dir = os.path.join(UPLOAD_FOLDER, 'found')
                os.makedirs(save_dir, exist_ok=True)
                full_path = os.path.join(save_dir, filename)
                file.save(full_path)
                img_path = f"data/raw/images/found/{filename}"

        db = get_db()
        try:
            # ── Duplicate check for admin ─────────────────────────────────────
            if session.get('role') == 'admin':
                with db.cursor() as cursor:
                    cursor.execute("""
                        SELECT f.id, u.full_name, u.email
                        FROM found_items f
                        JOIN users u ON f.user_id = u.id
                        WHERE f.category = %s
                        AND f.status = 'unmatched'
                        AND f.colour LIKE %s
                    """, (category, f'%{colour}%'))
                    existing = cursor.fetchone()

                if existing:
                    flash(f"⚠️ A similar found {category} was already reported by "
                          f"{existing['full_name']} ({existing['email']}). "
                          f"Please check existing reports before adding a duplicate.", 'warning')
                    return redirect(url_for('admin'))
            # ── End duplicate check ───────────────────────────────────────────

            with db.cursor() as cursor:
                cursor.execute("""
                    INSERT INTO found_items
                    (user_id, item_name, category, description, colour, image_path, location_found, date_found)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                """, (session['user_id'], item_name, category, description,
                      colour, img_path, location_found, date_found))
                db.commit()
                found_id = cursor.lastrowid

            full_img_path = os.path.join(BASE_DIR, img_path) if img_path else None
            matches = find_matches(description, full_img_path, search_in='lost')

            if matches:
                best = matches[0]
                with db.cursor() as cursor:
                    cursor.execute("""
                        INSERT INTO matches
                        (lost_item_id, found_item_id, nlp_score, cv_score, hybrid_score)
                        VALUES (%s,%s,%s,%s,%s)
                    """, (best['item']['id'], found_id,
                          best['nlp_score'], best['cv_score'], best['hybrid_score']))
                    db.commit()

                    cursor.execute("UPDATE found_items SET status='matched' WHERE id=%s", (found_id,))
                    cursor.execute("UPDATE lost_items  SET status='matched' WHERE id=%s",
                                   (best['item']['id'],))
                    db.commit()

                with db.cursor() as cursor:
                    cursor.execute("""
                        SELECT u.email, u.full_name, l.*
                        FROM lost_items l
                        JOIN users u ON l.user_id = u.id
                        WHERE l.id=%s
                    """, (best['item']['id'],))
                    lost_owner = cursor.fetchone()

                    cursor.execute("SELECT * FROM found_items WHERE id=%s", (found_id,))
                    found_item = cursor.fetchone()

                if lost_owner:
                    send_match_notification(
                        lost_owner['email'],
                        lost_owner['full_name'],
                        best['item'],
                        found_item,
                        best['hybrid_score']
                    )

                flash(f"✅ Found item reported! Match found with "
                      f"{best['hybrid_score']*100:.1f}% confidence. Student notified.", 'success')
            else:
                flash('✅ Found item reported! No matching lost item yet. '
                      'Students will be notified automatically when a match is found.', 'info')

            return redirect(url_for('dashboard'))
        finally:
            db.close()

    return render_template('report_found.html')

@app.route('/matches')
def matches():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    db = get_db()
    try:
        with db.cursor() as cursor:
            cursor.execute("""
                SELECT m.*,
                       l.item_name as lost_name, l.description as lost_desc,
                       l.image_path as lost_image, l.category as lost_category,
                       f.item_name as found_name, f.description as found_desc,
                       f.image_path as found_image, f.category as found_category
                FROM matches m
                JOIN lost_items l  ON m.lost_item_id  = l.id
                JOIN found_items f ON m.found_item_id = f.id
                WHERE l.user_id=%s OR f.user_id=%s
                ORDER BY m.matched_at DESC
            """, (session['user_id'], session['user_id']))
            all_matches = cursor.fetchall()
    finally:
        db.close()

    return render_template('matches.html', matches=all_matches)

@app.route('/claim/<int:match_id>', methods=['GET', 'POST'])
def claim(match_id):
    if 'user_id' not in session:
        return redirect(url_for('login'))

    if request.method == 'POST':
        proof_details = request.form['proof_details']
        proof_image   = None

        if 'proof_image' in request.files:
            file = request.files['proof_image']
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                save_dir = os.path.join(BASE_DIR, 'data', 'raw', 'images', 'proofs')
                os.makedirs(save_dir, exist_ok=True)
                file.save(os.path.join(save_dir, filename))
                proof_image = f"data/raw/images/proofs/{filename}"

        db = get_db()
        try:
            with db.cursor() as cursor:
                cursor.execute("""
                    INSERT INTO claims (match_id, user_id, proof_details, proof_image)
                    VALUES (%s,%s,%s,%s)
                """, (match_id, session['user_id'], proof_details, proof_image))
                db.commit()
            flash('✅ Claim submitted! Admin will review your proof and contact you shortly.', 'success')
            return redirect(url_for('matches'))
        finally:
            db.close()

    return render_template('claim.html', match_id=match_id)

@app.route('/admin')
def admin():
    if 'user_id' not in session or session.get('role') != 'admin':
        flash('Admin access required!', 'danger')
        return redirect(url_for('dashboard'))

    db = get_db()
    try:
        with db.cursor() as cursor:
            cursor.execute("SELECT COUNT(*) as c FROM users")
            total_users = cursor.fetchone()['c']
            cursor.execute("SELECT COUNT(*) as c FROM lost_items")
            total_lost = cursor.fetchone()['c']
            cursor.execute("SELECT COUNT(*) as c FROM found_items")
            total_found = cursor.fetchone()['c']
            cursor.execute("SELECT COUNT(*) as c FROM matches")
            total_matches = cursor.fetchone()['c']

            cursor.execute("""
                SELECT l.*, u.full_name, u.email, u.phone, u.student_id
                FROM lost_items l
                JOIN users u ON l.user_id = u.id
                ORDER BY l.created_at DESC LIMIT 10
            """)
            recent_lost = cursor.fetchall()

            cursor.execute("""
                SELECT c.*, u.full_name, u.email,
                       l.item_name as lost_name, f.item_name as found_name
                FROM claims c
                JOIN users u    ON c.user_id     = u.id
                JOIN matches m  ON c.match_id    = m.id
                JOIN lost_items  l ON m.lost_item_id  = l.id
                JOIN found_items f ON m.found_item_id = f.id
                WHERE c.status='pending'
                ORDER BY c.created_at DESC
            """)
            pending_claims = cursor.fetchall()
    finally:
        db.close()

    return render_template('admin.html',
                           total_users=total_users,
                           total_lost=total_lost,
                           total_found=total_found,
                           total_matches=total_matches,
                           recent_lost=recent_lost,
                           pending_claims=pending_claims)

@app.route('/admin/claim/<int:claim_id>/<action>')
def process_claim(claim_id, action):
    if session.get('role') != 'admin':
        return redirect(url_for('dashboard'))

    status = 'approved' if action == 'approve' else 'rejected'
    db = get_db()
    try:
        with db.cursor() as cursor:
            cursor.execute("UPDATE claims SET status=%s WHERE id=%s", (status, claim_id))
            db.commit()

            cursor.execute("""
                SELECT u.email, u.full_name FROM claims c
                JOIN users u ON c.user_id = u.id WHERE c.id=%s
            """, (claim_id,))
            user = cursor.fetchone()

        if user:
            msg = Message(
                subject=f"MSU Lost & Found — Claim {status.title()}",
                recipients=[user['email']]
            )
            if status == 'approved':
                msg.html = f"""
                <div style="font-family:Arial,sans-serif; max-width:600px; margin:0 auto;">
                    <div style="background:#003366; color:white; padding:20px; text-align:center;">
                        <h1>MSU Lost & Found System</h1>
                    </div>
                    <div style="padding:30px; background:#f9f9f9;">
                        <p>Dear <strong>{user['full_name']}</strong>,</p>
                        <div style="background:#d4edda; border-left:4px solid #2ECC71;
                                    padding:16px; border-radius:8px; margin:20px 0;">
                            <strong>✅ Your claim has been APPROVED!</strong><br><br>
                            Please visit the MSU Lost & Found office with your student ID
                            to collect your item.<br><br>
                            <strong>Office Location:</strong> Administration Block, Room 101<br>
                            <strong>Office Hours:</strong> Monday–Friday, 8:00 AM – 4:30 PM
                        </div>
                    </div>
                    <div style="background:#003366; color:white; padding:10px; text-align:center;">
                        <small>MSU Lost & Found System — Midlands State University</small>
                    </div>
                </div>
                """
            else:
                msg.html = f"""
                <div style="font-family:Arial,sans-serif; max-width:600px; margin:0 auto;">
                    <div style="background:#003366; color:white; padding:20px; text-align:center;">
                        <h1>MSU Lost & Found System</h1>
                    </div>
                    <div style="padding:30px; background:#f9f9f9;">
                        <p>Dear <strong>{user['full_name']}</strong>,</p>
                        <div style="background:#f8d7da; border-left:4px solid #E74C3C;
                                    padding:16px; border-radius:8px; margin:20px 0;">
                            <strong>❌ Your claim has been REJECTED</strong><br><br>
                            Unfortunately your claim was not approved.
                            Please visit the Lost & Found office for further assistance.
                        </div>
                    </div>
                    <div style="background:#003366; color:white; padding:10px; text-align:center;">
                        <small>MSU Lost & Found System — Midlands State University</small>
                    </div>
                </div>
                """
            mail.send(msg)

        flash(f'Claim {status} successfully! Student has been notified.', 'success')
    finally:
        db.close()

    return redirect(url_for('admin'))

@app.route('/uploaded/<path:filename>')
def uploaded_file(filename):
    from flask import send_from_directory
    return send_from_directory(BASE_DIR, filename)

if __name__ == '__main__':
    app.run(debug=config['flask']['debug'], host='0.0.0.0', port=5000)
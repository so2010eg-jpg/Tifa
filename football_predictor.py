import os
import glob
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib
from flask import Flask, request, render_template_string
from tqdm import tqdm

# --- مجلدات العمل ---
BASE = "https://www.football-data.co.uk/"
DOWNLOAD_PAGE = urljoin(BASE, "downloadm.php")
DATA_DIR = "data/csv"
MODELS_DIR = "models"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# --- تحميل ملفات CSV من الموقع ---
def find_csv_links(html):
    soup = BeautifulSoup(html, "lxml")
    links = []
    for a in soup.find_all("a", href=True):
        href = a['href']
        if href.lower().endswith(".csv"):
            links.append(urljoin(BASE, href))
    return sorted(set(links))

def download_file(url, outdir=DATA_DIR):
    local = os.path.join(outdir, url.split("/")[-1])
    if os.path.exists(local):
        return local
    try:
        r = requests.get(url, stream=True, timeout=30)
        r.raise_for_status()
        with open(local, 'wb') as f:
            for chunk in r.iter_content(1024*8):
                if chunk:
                    f.write(chunk)
        return local
    except Exception as e:
        print("Download failed:", url, e)
        return None

def download_all_csvs(limit=None):
    print("جاري تحميل ملفات البيانات...")
    r = requests.get(DOWNLOAD_PAGE, timeout=30)
    r.raise_for_status()
    links = find_csv_links(r.text)
    if limit:
        links = links[:limit]
    downloaded = []
    for link in links:
        local = download_file(link)
        if local:
            downloaded.append(local)
    print(f"تم تحميل {len(downloaded)} ملف CSV")
    return downloaded

# --- تجهيز البيانات ---
def normalize_cols(df):
    colmap = {}
    for c in df.columns:
        cl = c.strip().lower()
        if cl in ("date",):
            colmap[c] = "Date"
        if cl in ("hometeam","home"):
            colmap[c] = "HomeTeam"
        if cl in ("awayteam","away"):
            colmap[c] = "AwayTeam"
        if cl in ("hfthg", "fthg", "homegoalsfirsthalf", "fthg"):
            colmap[c] = "HTHG"
        if cl in ("ftahg", "ftag", "awaygoalsfirsthalf", "ftag"):
            colmap[c] = "HTAG"
        if cl in ("fthg", "fulltimehomegoals"):
            colmap[c] = "FTHG"
        if cl in ("ftag", "fulltimeawaygoals"):
            colmap[c] = "FTAG"
        if cl in ("hy", "home_yellow"):
            colmap[c] = "HY"
        if cl in ("ay", "away_yellow"):
            colmap[c] = "AY"
        if cl in ("hc", "home_corners"):
            colmap[c] = "HC"
        if cl in ("ac", "away_corners"):
            colmap[c] = "AC"
    df = df.rename(columns=colmap)
    if "Date" in df.columns:
        df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
    return df

def load_all_csvs():
    files = glob.glob(os.path.join(DATA_DIR, "*.csv"))
    if not files:
        raise RuntimeError("لا توجد ملفات بيانات. يرجى تنزيلها أولاً.")
    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f, engine='python', encoding='utf-8')
        except:
            df = pd.read_csv(f, engine='python', encoding='latin1')
        df = normalize_cols(df)
        if 'HomeTeam' in df.columns and 'AwayTeam' in df.columns:
            dfs.append(df)
    big = pd.concat(dfs, ignore_index=True, sort=False)
    big = big.sort_values("Date", na_position='last').reset_index(drop=True)
    return big

def add_half_stats(df):
    df['S2_HomeGoals'] = df['FTHG'] - df['HTHG']
    df['S2_AwayGoals'] = df['FTAG'] - df['HTAG']
    return df

def build_rolling_features(df, N=5):
    teams = pd.unique(df[['HomeTeam', 'AwayTeam']].values.ravel('K'))
    team_matches = {}
    for t in teams:
        team_matches[t] = df[(df['HomeTeam'] == t) | (df['AwayTeam'] == t)].sort_values('Date')

    rows = []
    for idx, r in tqdm(df.iterrows(), total=len(df), desc="بناء المميزات"):
        date = r['Date']
        home = r['HomeTeam']
        away = r['AwayTeam']

        def stats(team):
            hist = team_matches.get(team)
            if hist is None or hist.empty or pd.isna(date):
                return {'hf_gf': 0, 'hf_ga': 0,
                        's2_gf': 0, 's2_ga': 0}
            hist2 = hist[hist['Date'] < date].tail(N)
            if hist2.empty:
                return {'hf_gf': 0, 'hf_ga': 0,
                        's2_gf': 0, 's2_ga': 0}
            hf_gf = []
            hf_ga = []
            s2_gf = []
            s2_ga = []
            for _, h in hist2.iterrows():
                if h['HomeTeam'] == team:
                    hf_gf.append(h.get('HTHG', 0) if not pd.isna(h.get('HTHG')) else 0)
                    hf_ga.append(h.get('HTAG', 0) if not pd.isna(h.get('HTAG')) else 0)
                    s2_gf.append(h.get('S2_HomeGoals', 0) if not pd.isna(h.get('S2_HomeGoals')) else 0)
                    s2_ga.append(h.get('S2_AwayGoals', 0) if not pd.isna(h.get('S2_AwayGoals')) else 0)
                else:
                    hf_gf.append(h.get('HTAG', 0) if not pd.isna(h.get('HTAG')) else 0)
                    hf_ga.append(h.get('HTHG', 0) if not pd.isna(h.get('HTHG')) else 0)
                    s2_gf.append(h.get('S2_AwayGoals', 0) if not pd.isna(h.get('S2_AwayGoals')) else 0)
                    s2_ga.append(h.get('S2_HomeGoals', 0) if not pd.isna(h.get('S2_HomeGoals')) else 0)
            return {
                'hf_gf': np.mean(hf_gf),
                'hf_ga': np.mean(hf_ga),
                's2_gf': np.mean(s2_gf),
                's2_ga': np.mean(s2_ga)
            }

        h = stats(home)
        a = stats(away)

        rows.append({
            'Date': date,
            'HomeTeam': home,
            'AwayTeam': away,

            'home_hf_gf': h['hf_gf'],
            'home_hf_ga': h['hf_ga'],

            'away_hf_gf': a['hf_gf'],
            'away_hf_ga': a['hf_ga'],

            'home_s2_gf': h['s2_gf'],
            'home_s2_ga': h['s2_ga'],

            'away_s2_gf': a['s2_gf'],
            'away_s2_ga': a['s2_ga'],

            'HTHG': r.get('HTHG', np.nan),
            'HTAG': r.get('HTAG', np.nan),
            'S2_HomeGoals': r.get('S2_HomeGoals', np.nan),
            'S2_AwayGoals': r.get('S2_AwayGoals', np.nan),
        })

    return pd.DataFrame(rows)

def train_and_save_models(df):
    features = [
        'home_hf_gf', 'home_hf_ga',
        'away_hf_gf', 'away_hf_ga',
        'home_s2_gf', 'home_s2_ga',
        'away_s2_gf', 'away_s2_ga',
    ]

    models = {}

    # أهداف الشوط الأول
    mask_hf_home = ~df['HTHG'].isna()
    Xh = df.loc[mask_hf_home, features]
    yh = df.loc[mask_hf_home, 'HTHG']
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(Xh, yh)
    joblib.dump(model, os.path.join(MODELS_DIR, "hf_home_goals.pkl"))
    models["hf_home_goals"] = model

    mask_hf_away = ~df['HTAG'].isna()
    Xa = df.loc[mask_hf_away, features]
    ya = df.loc[mask_hf_away, 'HTAG']
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(Xa, ya)
    joblib.dump(model, os.path.join(MODELS_DIR, "hf_away_goals.pkl"))
    models["hf_away_goals"] = model

    # أهداف الشوط الثاني
    mask_s2_home = ~df['S2_HomeGoals'].isna()
    Xh = df.loc[mask_s2_home, features]
    yh = df.loc[mask_s2_home, 'S2_HomeGoals']
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(Xh, yh)
    joblib.dump(model, os.path.join(MODELS_DIR, "s2_home_goals.pkl"))
    models["s2_home_goals"] = model

    mask_s2_away = ~df['S2_AwayGoals'].isna()
    Xa = df.loc[mask_s2_away, features]
    ya = df.loc[mask_s2_away, 'S2_AwayGoals']
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(Xa, ya)
    joblib.dump(model, os.path.join(MODELS_DIR, "s2_away_goals.pkl"))
    models["s2_away_goals"] = model

    return models

def load_models():
    models = {}
    models["hf_home_goals"] = joblib.load(os.path.join(MODELS_DIR, "hf_home_goals.pkl"))
    models["hf_away_goals"] = joblib.load(os.path.join(MODELS_DIR, "hf_away_goals.pkl"))
    models["s2_home_goals"] = joblib.load(os.path.join(MODELS_DIR, "s2_home_goals.pkl"))
    models["s2_away_goals"] = joblib.load(os.path.join(MODELS_DIR, "s2_away_goals.pkl"))
    return models

# --- Flask web app ---
app = Flask(__name__)

# تحميل البيانات والنماذج عند بدء التطبيق
print("تحميل البيانات...")
download_all_csvs(limit=10)  # يمكنك زيادة العدد لاحقاً
print("قراءة البيانات...")
df_raw = load_all_csvs()
df_raw = add_half_stats(df_raw)
print("بناء مميزات...")
df_features = build_rolling_features(df_raw)
print("تدريب النماذج...")
models = train_and_save_models(df_features)
print("النماذج جاهزة.")

# فرق متاحة
teams = sorted(pd.unique(df_features[['HomeTeam','AwayTeam']].values.ravel('K')))

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="UTF-8" />
<title>توقعات المباريات - الشوط الأول والثاني</title>
<style>
  body { font-family: Arial, sans-serif; background: #f4f4f4; padding: 20px; }
  h1 { color: #2c3e50; }
  select, button { padding: 8px; font-size: 16px; margin: 5px; }
  .result { background: #fff; padding: 15px; margin-top: 20px; border-radius: 5px; box-shadow: 0 0 5px #ccc; }
</style>
</head>
<body>
<h1>توقعات المباريات (الشوط الأول والثاني)</h1>
<form method="post">
  <label>اختر الفريق المضيف:</label>
  <select name="home_team" required>
    <option value="">-- اختر --</option>
    {% for t in teams %}
      <option value="{{t}}" {% if selected_home==t %}selected{% endif %}>{{t}}</option>
    {% endfor %}
  </select>
  <br/>
  <label>اختر الفريق الضيف:</label>
  <select name="away_team" required>
    <option value="">-- اختر --</option>
    {% for t in teams %}
      <option value="{{t}}" {% if selected_away==t %}selected{% endif %}>{{t}}</option>
    {% endfor %}
  </select>
  <br/>
  <button type="submit">توقع النتيجة</button>
</form>

{% if prediction %}
<div class="result">
<h2>نتائج التوقع</h2>
<p><b>الشوط الأول:</b> {{prediction.hf_home}} - {{prediction.hf_away}}</p>
<p><b>الشوط الثاني:</b> {{prediction.s2_home}} - {{prediction.s2_away}}</p>
</div>
{% endif %}

</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    selected_home = ""
    selected_away = ""
    if request.method == "POST":
        selected_home = request.form.get("home_team")
        selected_away = request.form.get("away_team")
        if selected_home and selected_away and selected_home != selected_away:
            # تجهيز مميزات الفريقين (نستخدم آخر 5 مباريات في البيانات)
            def get_team_stats(team):
                hist = df_raw[(df_raw['HomeTeam']==team) | (df_raw['AwayTeam']==team)].sort_values('Date').tail(5)
                hf_gf = []
                hf_ga = []
                s2_gf = []
                s2_ga = []
                for _, row in hist.iterrows():
                    if row['HomeTeam'] == team:
                        hf_gf.append(row['HTHG'])
                        hf_ga.append(row['HTAG'])
                        s2_gf.append(row['S2_HomeGoals'])
                        s2_ga.append(row['S2_AwayGoals'])
                    else:
                        hf_gf.append(row['HTAG'])
                        hf_ga.append(row['HTHG'])
                        s2_gf.append(row['S2_AwayGoals'])
                        s2_ga.append(row['S2_HomeGoals'])
                return {
                    'hf_gf': np.mean(hf_gf) if hf_gf else 0,
                    'hf_ga': np.mean(hf_ga) if hf_ga else 0,
                    's2_gf': np.mean(s2_gf) if s2_gf else 0,
                    's2_ga': np.mean(s2_ga) if s2_ga else 0,
                }
            home_stats = get_team_stats(selected_home)
            away_stats = get_team_stats(selected_away)

            features = [
                home_stats['hf_gf'], home_stats['hf_ga'],
                away_stats['hf_gf'], away_stats['hf_ga'],
                home_stats['s2_gf'], home_stats['s2_ga'],
                away_stats['s2_gf'], away_stats['s2_ga'],
            ]
            # تحويل لقائمة 2D للنموذج
            X = np.array(features).reshape(1, -1)

            hf_home_goals = models["hf_home_goals"].predict(X)[0]
            hf_away_goals = models["hf_away_goals"].predict(X)[0]
            s2_home_goals = models["s2_home_goals"].predict(X)[0]
            s2_away_goals = models["s2_away_goals"].predict(X)[0]

            prediction = {
                "hf_home": round(hf_home_goals),
                "hf_away": round(hf_away_goals),
                "s2_home": round(s2_home_goals),
                "s2_away": round(s2_away_goals),
            }

    return render_template_string(HTML_TEMPLATE, teams=teams, prediction=prediction,
                                  selected_home=selected_home, selected_away=selected_away)

if __name__ == "__main__":
    app.run(debug=True)
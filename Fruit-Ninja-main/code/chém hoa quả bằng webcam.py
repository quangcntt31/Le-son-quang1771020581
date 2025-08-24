import sys, os, cv2, time, random, math
import numpy as np
import pygame
import mediapipe as mp
from collections import deque

# =================== INIT WINDOW & AUDIO ===================
pygame.init()
GAME_WIDTH, GAME_HEIGHT = 800, 720
CAM_WIDTH,  CAM_HEIGHT  = 720, 720
WIN_WIDTH,  WIN_HEIGHT  = GAME_WIDTH + CAM_WIDTH, GAME_HEIGHT
win = pygame.display.set_mode((WIN_WIDTH, WIN_HEIGHT))
pygame.display.set_caption("Fruit Ninja Pro - Enhanced Version")

clock = pygame.time.Clock()
FPS_LIMIT = 60

# Audio (safe fallback)
_audio_ok = True
try:
    pygame.mixer.init()
except Exception as e:
    print("Warning: mixer init failed:", e)
    _audio_ok = False

def load_sound_any(basename):
    for name in (basename, basename+".wav", basename+".mp3", basename+".ogg"):
        path = os.path.join("sounds", name)
        if _audio_ok and os.path.isfile(path):
            try:
                return pygame.mixer.Sound(path)
            except Exception as e:
                print("Warning loading sound:", path, e)
    return None

sound_bomb     = load_sound_any("bomb_explode")
sound_slice    = load_sound_any("fruit_slice")
sound_swipe    = load_sound_any("knife_swipe")
sound_combo    = load_sound_any("combo_hit")

# =================== CAMERA + MEDIAPIPE ===================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3,
    model_complexity=1,
)
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
cap.set(cv2.CAP_PROP_FPS, 120)

def frame_to_surface(frame_bgr):
    """Hiển thị camera đúng chiều (không xoay 90°). Vẫn lật gương để chém tự nhiên."""
    frame_bgr = cv2.flip(frame_bgr, 1)
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    surf = pygame.image.frombuffer(rgb.tobytes(), (w, h), 'RGB')
    return surf, frame_bgr, rgb

# =================== ASSETS & AUTO-MATCH SLICES ===================
ASSET_DIR = os.path.join("assets", "fruits")

def load_image(path):
    return pygame.image.load(path).convert_alpha()  # Changed to convert_alpha() to preserve alpha channel

def extract_components_with_rects(sheet, alpha_thr=5):
    """Trả về danh sách (surface, rect, area) theo connected component của alpha>thr."""
    W, H = sheet.get_width(), sheet.get_height()
    arr_a = pygame.surfarray.pixels_alpha(sheet)
    mask = arr_a > alpha_thr
    visited = np.zeros_like(mask, dtype=bool)

    comps = []
    for x in range(W):
        for y in range(H):
            if mask[x, y] and not visited[x, y]:
                stack = [(x, y)]
                minx, maxx, miny, maxy = x, x, y, y
                count = 0
                while stack:
                    cx, cy = stack.pop()
                    if (0 <= cx < W and 0 <= cy < H and mask[cx, cy] and not visited[cx, cy]):
                        visited[cx, cy] = True
                        count += 1
                        if cx < minx: minx = cx
                        if cx > maxx: maxx = cx
                        if cy < miny: miny = cy
                        if cy > maxy: maxy = cy
                        stack.extend([(cx+1,cy),(cx-1,cy),(cx,cy+1),(cx,cy-1)])
                rect = pygame.Rect(minx, miny, maxx-minx+1, maxy-miny+1)
                sub = sheet.subsurface(rect).copy()
                comps.append((sub, rect, count))
    del arr_a
    comps.sort(key=lambda t: (t[1].y, t[1].x))
    return comps

def scale64(surf):
    return pygame.transform.smoothscale(surf, (64, 64))

def pack_fruits_with_self_slices(fruits_sheet_path):
    """
    Extract fruits from sheet and create slices by splitting the fruit image in half.
    Trả về list các entry: { 'fruit':surface, 'slices':(left,right), 'color':(r,g,b) }
    """
    fruit_sheet = load_image(fruits_sheet_path)
    fruits_cc = extract_components_with_rects(fruit_sheet)
    entries = []
    for f_surf, f_rect, f_area in fruits_cc:
        fs = scale64(f_surf)
        half_width = fs.get_width() // 2
        left = scale64(fs.subsurface((0, 0, half_width, fs.get_height())))
        right = scale64(fs.subsurface((half_width, 0, half_width, fs.get_height())))
        pixels = pygame.surfarray.pixels3d(fs)
        color = tuple(np.mean(pixels, axis=(0,1)).astype(int))
        entries.append({
            "fruit": fs,
            "slices": (left, right),
            "color": color
        })
    return entries

fruit_entries = pack_fruits_with_self_slices(os.path.join(ASSET_DIR, "Fruits_2.png"))

# Load background image
background_img = None
background_path = os.path.join(ASSET_DIR, "background.png")
if os.path.isfile(background_path):
    background_img = load_image(background_path)
    background_img = pygame.transform.smoothscale(background_img, (GAME_WIDTH, GAME_HEIGHT))

# Bomb
bomb_img = None
bomb_path = os.path.join(ASSET_DIR, "bomb100.png")
if os.path.isfile(bomb_path):
    bomb_img = load_image(bomb_path)
    bomb_img = pygame.transform.smoothscale(bomb_img, (64,64))

# Knife model (red blade, darker red hilt)
knife_surf = pygame.Surface((20, 50), pygame.SRCALPHA)
pygame.draw.polygon(knife_surf, (255, 60, 60), [(10, 0), (0, 50), (20, 50)])  # Red blade
pygame.draw.rect(knife_surf, (150, 50, 50), (5, 40, 10, 10))  # Darker red hilt

# =================== TRAIL & PREDICT ===================
class MotionPredictor:
    def __init__(self, history_size=7, prediction_steps=3, smooth=0.7):
        self.history = deque(maxlen=history_size)
        self.prediction_steps = prediction_steps
        self.smooth = smooth
        self.v = (0.0, 0.0)
    def update(self, p):
        if self.history:
            lx, ly = self.history[-1]
            dx, dy = p[0]-lx, p[1]-ly
            self.v = (self.smooth*self.v[0] + (1-self.smooth)*dx,
                      self.smooth*self.v[1] + (1-self.smooth)*dy)
        self.history.append(p)
    def predict(self):
        if not self.history: return []
        preds = []
        x, y = self.history[-1]
        for i in range(1, self.prediction_steps+1):
            px = max(-50, min(GAME_WIDTH + 50, x + self.v[0]*i))
            py = max(-50, min(GAME_HEIGHT + 50, y + self.v[1]*i))
            preds.append((px,py))
        return preds

predictors = {"main": MotionPredictor()}
knife_trails = {"main": deque(maxlen=12)}
last_swipe_play = {"main": 0.0}
SWIPE_COOLDOWN = 0.08

def smooth_point(history, p, max_len=7):
    history.append(p)
    if len(history)>max_len: history.popleft()
    ax = int(np.mean([x for x,y in history]))
    ay = int(np.mean([y for x,y in history]))
    return (ax, ay)

def draw_knife_trail(surface, trail, color=(255, 60, 60)):
    if len(trail) <= 1: return
    pygame.draw.lines(surface, color, False, list(trail), 4)
    for i in range(len(trail)-1):
        a, b = trail[i], trail[i+1]
        dx, dy = b[0]-a[0], b[1]-a[1]
        length = max(1, math.hypot(dx,dy))
        hl = pygame.Surface((int(length), 8), pygame.SRCALPHA)
        for j in range(4):
            alpha = max(0, 120 - j*30)
            pygame.draw.line(hl, (*color[:3], alpha), (0,4-j), (length,4-j), 1)
        angle = math.degrees(math.atan2(dy, dx))
        rot = pygame.transform.rotate(hl, -angle)
        surface.blit(rot, (a[0]-rot.get_width()//2, a[1]-rot.get_height()//2))

def draw_prediction_lines(surface, preds, color=(255, 100, 100, 150)):
    if len(preds)<=1: return
    base = color[:3]; alpha = color[3] if len(color)>=4 else 180
    tmp = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
    for i in range(len(preds)-1):
        s, e = preds[i], preds[i+1]
        pygame.draw.line(tmp, (*base, alpha), s, e, 2)
    surface.blit(tmp, (0,0))

def draw_knife(surface, pos, direction, color=(255, 60, 60)):
    if not pos: return
    dx, dy = direction
    angle = math.degrees(math.atan2(dy, dx))
    rot_knife = pygame.transform.rotate(knife_surf, -angle - 90)
    rect = rot_knife.get_rect(center=pos)
    surface.blit(rot_knife, rect)

# =================== FX ===================
class Particle:
    def __init__(self, x,y,color,v=2,size=(2,6),g=0.1,life=30):
        self.x,self.y = x,y
        self.color = color
        self.size = random.randint(*size)
        self.vx = random.uniform(-v, v)
        self.vy = random.uniform(-v, v)
        self.g = g
        self.life = life
        self.max_life = life
    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.vy += self.g
        self.life -= 1
    def draw(self, surf):
        if self.life<=0: return
        a = int(255 * (self.life/self.max_life))
        s = pygame.Surface((self.size*2, self.size*2), pygame.SRCALPHA)
        pygame.draw.circle(s, (*self.color, a), (self.size,self.size), self.size)
        surf.blit(s, (int(self.x-self.size), int(self.y-self.size)))

class Explosion:
    def __init__(self, x,y, is_bomb=False, color=(255,255,255)):
        self.parts = []
        self.time = 30
        if is_bomb:
            cols = [(255,60,60),(255,150,60),(255,255,255)]
            for _ in range(70):
                c = random.choice(cols)
                self.parts.append(Particle(x,y,c,v=9,size=(3,9),g=0.06,life=random.randint(22,40)))
            self.is_bomb=True
            self.shockwave_radius = 0
            self.shockwave_max = 200
            self.shockwave_time = 20
        else:
            self.is_bomb=False
            for _ in range(24):
                self.parts.append(Particle(x,y,color,v=5,size=(2,6),g=0.10,life=random.randint(12,26)))
            self.shockwave_time = 0
    def update(self):
        self.time -= 1
        for p in self.parts[:]:
            p.update()
            if p.life<=0: self.parts.remove(p)
        if self.is_bomb and self.shockwave_time > 0:
            self.shockwave_radius += self.shockwave_max / self.shockwave_time
            self.shockwave_time -= 1
        return self.time>0 or len(self.parts)>0
    def draw(self, surf):
        for p in self.parts:
            p.draw(surf)
        if self.is_bomb and self.shockwave_time > 0:
            alpha = int(100 * (self.shockwave_time / 20))
            pygame.draw.circle(surf, (255, 100, 100, alpha), (int(self.parts[0].x) if self.parts else GAME_WIDTH//2, int(self.parts[0].y) if self.parts else GAME_HEIGHT//2), int(self.shockwave_radius), 2)

# =================== ENTITIES ===================
class Fruit:
    def __init__(self):
        entry = random.choice(fruit_entries)
        self.img = entry["fruit"]
        self.slice_pair = entry["slices"]
        self.color = entry["color"]
        self.x = random.randint(100, GAME_WIDTH-100)
        self.y = GAME_HEIGHT + 10
        self.vy = random.uniform(-25, -15)
        self.vx = random.uniform(-3, 3)
        self.radius = 22
        self.is_bomb = False
        self.is_item = None
        self.alive = True
    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.vy += 0.10
        if self.x - self.radius <= 0 or self.x + self.radius >= GAME_WIDTH:
            self.vx *= -0.9
            self.vy *= 0.95
    def draw(self, surf):
        rect = self.img.get_rect(center=(int(self.x), int(self.y)))
        surf.blit(self.img, rect)

class Bomb(Fruit):
    def __init__(self):
        super().__init__()
        self.img = bomb_img if bomb_img else pygame.Surface((64,64), pygame.SRCALPHA)
        if not bomb_img:
            pygame.draw.circle(self.img, (30,30,30), (32,32), 30)
            pygame.draw.circle(self.img, (255,0,0), (46,18), 6)
        self.vy = random.uniform(-25, -15)
        self.is_bomb = True
        self.color = (255, 0, 0)

class Item(Fruit):
    def __init__(self, item_type):
        super().__init__()
        self.vy = random.uniform(-25, -15)
        self.is_item = item_type
        self.img = pygame.Surface((64,64), pygame.SRCALPHA)
        if item_type == "slow":
            pygame.draw.circle(self.img, (0, 0, 255), (32,32), 30)
        elif item_type == "freeze":
            pygame.draw.circle(self.img, (0, 255, 255), (32,32), 30)
        elif item_type == "heal":
            pygame.draw.circle(self.img, (0, 255, 0), (32,32), 30)
        self.color = (255, 255, 255)

class FruitSlice:
    def __init__(self, img, x, y, vx, vy, rot_speed):
        self.img = img
        self.x, self.y = x, y
        self.vx, self.vy = vx, vy
        self.rot = 0.0
        self.rot_speed = rot_speed
        self.alive = True
    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.vy += 0.33
        if self.y > GAME_HEIGHT + 80:
            self.alive = False
    def draw(self, surf):
        rotated = pygame.transform.rotate(self.img, self.rot)
        rect = rotated.get_rect(center=(int(self.x), int(self.y)))
        surf.blit(rotated, rect)

# =================== GAME STATE ===================
fruits = []
slices_fx = []
slice_pieces = []
score = 0
lives = 10
combo = 0
last_slice_time = 0
combo_timeout = 6.0
level = 1
slow_time = 0
freeze_time = 0
shake_time = 0
shake_amp = 0
red_border_time = 0
item_types = ["slow", "freeze", "heal"]

def get_two_hands(results, image_w, image_h):
    if not getattr(results, "multi_hand_landmarks", None) or not getattr(results, "multi_handedness", None):
        return []
    data = []
    for idx, lms in enumerate(results.multi_hand_landmarks):
        handed = results.multi_handedness[idx]
        label = handed.classification[0].label
        xs = [max(-50, min(image_w+50, lm.x*image_w)) for lm in lms.landmark]
        ys = [max(-50, min(image_h+50, lm.y*image_h)) for lm in lms.landmark]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        cx = (min_x+max_x)/2
        cy = (min_y+max_y)/2
        area = (max_x-min_x)*(max_y-min_y)
        data.append((label, cx, cy, lms, area))
    data.sort(key=lambda x: x[4], reverse=True)
    return data[:1]

def is_knife_gesture(lms):
    thumb_tip = lms.landmark[4]
    index_tip = lms.landmark[8]
    middle_tip = lms.landmark[12]
    ring_tip = lms.landmark[16]
    pinky_tip = lms.landmark[20]
    pinch_dist = math.hypot(thumb_tip.x - index_tip.x, thumb_tip.y - index_tip.y)
    middle_closed = math.hypot(middle_tip.x - lms.landmark[9].x, middle_tip.y - lms.landmark[9].y) < 0.15
    ring_closed = math.hypot(ring_tip.x - lms.landmark[13].x, ring_tip.y - lms.landmark[13].y) < 0.15
    pinky_closed = math.hypot(pinky_tip.x - lms.landmark[17].x, pinky_tip.y - lms.landmark[17].y) < 0.15
    return pinch_dist < 0.08 and (middle_closed or ring_closed or pinky_closed)

def start_screen():
    font = pygame.font.Font(None, 64)
    small = pygame.font.Font(None, 28)
    modes = ["Classic", "Arcade (60 giây)", "Endless Hard", "Challenge"]
    selected_mode = "Classic"
    running = True
    while running:
        win.fill((246,248,255))
        txt = font.render("FRUIT NINJA PRO", True, (20,20,20))
        win.blit(txt, (WIN_WIDTH//2 - txt.get_width()//2, 80))
        s1 = small.render("One hand => red knife", True, (30,70,170))
        s2 = small.render("Cut fruit -> splits into correct two halves", True, (30,70,170))
        s3 = small.render("Select Mode with 1-4, then SPACE to start", True, (0,120,255))
        win.blit(s1, (WIN_WIDTH//2 - s1.get_width()//2, 170))
        win.blit(s2, (WIN_WIDTH//2 - s2.get_width()//2, 205))
        win.blit(s3, (WIN_WIDTH//2 - s3.get_width()//2, 260))
        for i, mode in enumerate(modes):
            m_txt = small.render(f"{i+1}: {mode}", True, (255,0,0) if mode == selected_mode else (0,0,0))
            win.blit(m_txt, (WIN_WIDTH//2 - m_txt.get_width()//2, 300 + i*30))
        pygame.display.flip()
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                pygame.quit(); cap.release(); sys.exit(0)
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    running = False
                elif e.key in [pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4]:
                    selected_mode = modes[e.key - pygame.K_1]
        clock.tick(30)
    return selected_mode

def game_loop(mode):
    global score, lives, fruits, slices_fx, slice_pieces, combo, level, slow_time, freeze_time, shake_time, shake_amp, red_border_time, last_slice_time
    score, lives, combo, level = 0, 10, 0, 1
    fruits.clear(); slices_fx.clear(); slice_pieces.clear()
    predictors["main"] = MotionPredictor()
    knife_trails["main"].clear()
    slow_time = 0
    freeze_time = 0
    shake_time = 0
    shake_amp = 0
    red_border_time = 0
    last_slice_time = 0
    timer = 3600 if mode == "Arcade (60 giây)" else 0
    spawn_prob = 0.03 if mode != "Endless Hard" else 0.06
    no_miss_loss = mode == "Endless Hard"

    prev_time = time.time()
    running = True
    game_over = False

    while running:
        ok, frame = cap.read()
        if not ok:
            print("Camera read failed")
            break

        cam_surf, frame_bgr, frame_rgb = frame_to_surface(frame)
        h, w = frame_bgr.shape[:2]
        results = hands.process(frame_rgb)

        if getattr(results, "multi_hand_landmarks", None):
            for handLms in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame_bgr, handLms, mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style()
                )

        if not game_over:
            if random.random() < spawn_prob + 0.005 * (level - 1):
                r = random.random()
                if r < 0.15:
                    fruits.append(Bomb())
                elif r < 0.20:
                    item_type = random.choice(item_types)
                    fruits.append(Item(item_type))
                else:
                    fruits.append(Fruit())

        if slow_time > 0: slow_time -= 1
        if freeze_time > 0: freeze_time -= 1
        if shake_time > 0: shake_time -= 1
        if red_border_time > 0: red_border_time -= 1
        if timer > 0:
            timer -= 1
            if timer <= 0 and mode == "Arcade (60 giây)":
                game_over = True

        if freeze_time == 0:
            gravity = 0.03 if slow_time > 0 else 0.10
            for obj in fruits:
                obj.vy += gravity
                obj.update()
        for sp in slice_pieces[:]:
            sp.update()
            if not sp.alive: slice_pieces.remove(sp)
        slices_fx[:] = [e for e in slices_fx if e.update()]

        knife_positions = {}
        trail_positions = {}
        knife_directions = {}
        present = set()
        hands_data = get_two_hands(results, w, h)
        for label, cx_img, cy_img, lms, area in hands_data:
            tip = lms.landmark[8]
            gx = int(tip.x * GAME_WIDTH)
            gy = int(tip.y * GAME_HEIGHT)
            key = "main"
            present.add(key)
            predictors[key].update((gx,gy))
            pos = smooth_point(knife_trails[key], (gx,gy))
            trail_positions[key] = pos
            if predictors[key].v:
                knife_directions[key] = predictors[key].v
            else:
                knife_directions[key] = (0, -1)
            if is_knife_gesture(lms):
                knife_positions[key] = pos
        if "main" not in present and knife_trails["main"]:
            knife_trails["main"].popleft()

        def line_circle_intersect(a, b, cx, cy, r):
            dx = b[0] - a[0]
            dy = b[1] - a[1]
            d = math.hypot(dx, dy)
            if d == 0: return math.hypot(a[0] - cx, a[1] - cy) <= r
            fx = a[0] - cx
            fy = a[1] - cy
            t = - (fx * dx + fy * dy) / d**2
            if t < 0: return math.hypot(fx, fy) <= r
            if t > 1: return math.hypot(b[0] - cx, b[1] - cy) <= r
            px = a[0] + t * dx
            py = a[1] + t * dy
            return math.hypot(px - cx, py - cy) <= r

        if not game_over:
            for obj in fruits[:]:
                hit_any = False
                for hk, trail in knife_trails.items():
                    if len(trail) < 2: continue
                    for i in range(len(trail)-1):
                        a = trail[i]
                        b = trail[i+1]
                        if line_circle_intersect(a, b, obj.x, obj.y, obj.radius + 10):
                            now = time.time()
                            if obj.is_bomb:
                                if sound_bomb: sound_bomb.play()
                                lives -= 1
                                red_border_time = 10
                                shake_time = 10
                                shake_amp = 5
                                slices_fx.append(Explosion(obj.x, obj.y, is_bomb=True))
                                if lives <= 0: game_over = True
                            elif obj.is_item:
                                if obj.is_item == "slow":
                                    slow_time = 180
                                elif obj.is_item == "freeze":
                                    freeze_time = 120
                                elif obj.is_item == "heal":
                                    lives += 1
                                slices_fx.append(Explosion(obj.x, obj.y, is_bomb=False, color=obj.color))
                            else:
                                if sound_slice: sound_slice.play()
                                left_img, right_img = obj.slice_pair
                                slice_pieces.append(FruitSlice(left_img, obj.x, obj.y, -2.5, -6.0, -7.0))
                                slice_pieces.append(FruitSlice(right_img, obj.x, obj.y, 2.5, -6.0, 7.0))
                                slices_fx.append(Explosion(obj.x, obj.y, is_bomb=False, color=obj.color))
                                if now - last_slice_time < combo_timeout:
                                    combo += 1
                                    if combo > 1 and sound_combo: sound_combo.play()
                                    shake_time = 5
                                    shake_amp = 2
                                else:
                                    combo = 1
                                last_slice_time = now
                                multiplier = 1 if combo < 2 else 2 if combo < 3 else 3 if combo < 5 else 5
                                score += multiplier
                                if score // 50 >= level:
                                    level += 1
                            fruits.remove(obj)
                            hit_any = True
                            break
                    if hit_any: break
                if hit_any: continue
                if obj.y > GAME_HEIGHT + obj.radius:
                    if not obj.is_bomb and not obj.is_item and not no_miss_loss:
                        lives -= 1
                        red_border_time = 10
                        combo = 0
                        if lives <= 0: game_over = True
                    elif not obj.is_bomb and not obj.is_item:
                        combo = 0
                    fruits.remove(obj)

        game_surf = pygame.Surface((GAME_WIDTH, GAME_HEIGHT))
        if background_img:
            game_surf.blit(background_img, (0, 0))  # Set background image
        else:
            game_surf.fill((240,248,255))  # Fallback to original color if no background
        for f in fruits: f.draw(game_surf)
        for sp in slice_pieces: sp.draw(game_surf)
        for fx in slices_fx: fx.draw(game_surf)

        if len(knife_trails["main"])>1:
            draw_knife_trail(game_surf, list(knife_trails["main"]))
        rp = predictors["main"].predict()
        if rp and knife_trails["main"]:
            draw_prediction_lines(game_surf, [knife_trails["main"][-1]]+rp)

        if "main" in knife_positions:
            draw_knife(game_surf, knife_positions["main"], knife_directions.get("main", (0, -1)))

        now_t = time.time()
        tr = knife_trails["main"]
        if len(tr)>1:
            sp = math.hypot(tr[-1][0]-tr[-2][0], tr[-1][1]-tr[-2][1])
            if sp>40 and (now_t - last_swipe_play["main"])>SWIPE_COOLDOWN:
                if sound_swipe: sound_swipe.play()
                last_swipe_play["main"] = now_t

        font = pygame.font.Font(None, 34)
        game_surf.blit(font.render(f"Score: {score}", True, (10,10,10)), (10,10))
        game_surf.blit(font.render(f"Combo: {combo}", True, (10,10,10)), (10,40))
        game_surf.blit(font.render(f"Level: {level}", True, (10,10,10)), (10,70))
        game_surf.blit(font.render(f"Lives: {lives}", True, (220,30,30)), (10,100))
        if timer > 0:
            game_surf.blit(font.render(f"Time: {timer//60}", True, (10,10,10)), (10,130))

        if red_border_time > 0:
            alpha = int(100 * (1 + math.sin(20 * red_border_time)) / 2)
            red_surf = pygame.Surface((GAME_WIDTH, GAME_HEIGHT), pygame.SRCALPHA)
            red_surf.fill((255, 0, 0, alpha))
            game_surf.blit(red_surf, (0,0))
            pygame.draw.rect(game_surf, (255,0,0), (0,0,GAME_WIDTH,GAME_HEIGHT), 5)

        if game_over:
            big = pygame.font.Font(None, 72)
            t = big.render("GAME OVER", True, (255,60,60))
            game_surf.blit(t, (GAME_WIDTH//2 - t.get_width()//2, GAME_HEIGHT//2 - 60))
            small = pygame.font.Font(None, 30)
            r = small.render("Press R to restart or Q to quit", True, (240,200,60))
            game_surf.blit(r, (GAME_WIDTH//2 - r.get_width()//2, GAME_HEIGHT//2 + 10))

        curr = time.time()
        fps = int(1.0 / max(1e-6, (curr - prev_time)))
        prev_time = curr
        cv2.rectangle(frame_bgr, (0,0), (min(CAM_WIDTH, int((fps/120.0)*CAM_WIDTH)), 20),
                      (0,255,0) if fps>80 else (0,255,255) if fps>40 else (255,0,0), -1)
        cv2.putText(frame_bgr, f"{fps} FPS", (10,15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)

        right_surf = pygame.image.frombuffer(cv2.cvtColor(cv2.flip(frame_bgr,1), cv2.COLOR_BGR2RGB).tobytes(), (w,h), 'RGB')
        right_surf = pygame.transform.scale(right_surf, (CAM_WIDTH, CAM_HEIGHT))

        win.fill((0,0,0))
        shake_x = random.randint(-shake_amp, shake_amp) if shake_time > 0 else 0
        shake_y = random.randint(-shake_amp, shake_amp) if shake_time > 0 else 0
        win.blit(game_surf, (shake_x, shake_y))
        win.blit(right_surf, (GAME_WIDTH, 0))
        pygame.display.flip()

        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    running = False
                if game_over:
                    if e.key == pygame.K_r:
                        return game_loop(mode)
                    if e.key == pygame.K_q:
                        running = False

        clock.tick(FPS_LIMIT)

# =================== ENTRY ===================
if __name__ == "__main__":
    try:
        mode = start_screen()
        game_loop(mode)
    finally:
        cap.release()
        pygame.quit()
        cv2.destroyAllWindows()

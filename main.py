import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyBboxPatch
from matplotlib.animation import FuncAnimation
import time
from datetime import datetime
from dataclasses import dataclass
from typing import List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

@dataclass
class FlightData:
    """Uçuş verilerini tutan sınıf"""
    altitude: int = 25000
    speed: int = 450
    heading: int = 270
    pitch: float = 2.5
    roll: float = 0.0
    g_force: float = 1.0
    fuel: int = 85
    weapons: str = "AIM-120C"
    master_mode: str = "A-A"  # Air-to-Air
    radar_range: int = 40
    
@dataclass
class Target:
    """Hedef bilgilerini tutan sınıf"""
    x: int
    y: int
    width: int
    height: int
    distance: float
    speed: float
    type: str
    threat_level: int
    locked: bool = False
    tracking_id: str = ""

class AdvancedF16HUD:
    """Gelişmiş F-16 HUD Simülasyonu"""
    
    def __init__(self, image_path: str = None):
        self.image_path = image_path
        self.image = None
        self.processed_image = None
        self.flight_data = FlightData()
        self.targets: List[Target] = []
        self.horizon_line = None
        self.hud_color_primary = (0, 255, 0)
        self.hud_color_warning = (0, 0, 255)
        self.hud_color_info = (255, 255, 0)
        self.frame_count = 0
        self.scan_angle = 0
        
    def load_and_process_image(self):
        """Görüntüyü yükle ve işle"""
        if self.image_path:
            self.image = cv2.imread(self.image_path)
            if self.image is None:
                print(f"Uyarı: {self.image_path} bulunamadı, örnek görüntü oluşturuluyor...")
                self.create_sample_image()
        else:
            self.create_sample_image()
            
        # Görüntüyü yeniden boyutlandır
        height, width = self.image.shape[:2]
        if width > 1280:
            scale = 1280 / width
            new_width = int(width * scale)
            new_height = int(height * scale)
            self.image = cv2.resize(self.image, (new_width, new_height))
            
    def create_sample_image(self):
        """Örnek bir görüntü oluştur"""
        self.image = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Gökyüzü gradyanı
        for i in range(360):
            color = (100 - i//4, 120 - i//4, 200 - i//5)
            cv2.rectangle(self.image, (0, i), (1280, i+1), color, -1)
        # Zemin
        for i in range(360, 720):
            color = (50 + (i-360)//10, 80 + (i-360)//10, 50 + (i-360)//10)
            cv2.rectangle(self.image, (0, i), (1280, i+1), color, -1)
            
    def detect_horizon(self):
        """Ufuk çizgisini tespit et"""
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, 
                                minLineLength=self.image.shape[1]//3, maxLineGap=20)
        
        if lines is not None:
            # En uzun yatay çizgiyi bul
            best_line = None
            max_length = 0
            
            for line in lines:
                x1, y1, x2, y2 = line[0]
                length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                angle = np.abs(np.arctan2(y2-y1, x2-x1))
                
                # Yataya yakın çizgileri tercih et
                if angle < np.pi/6 and length > max_length:
                    max_length = length
                    best_line = line[0]
                    
            if best_line is not None:
                self.horizon_line = best_line
                
    def detect_targets(self):
        """Hedefleri tespit et"""
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        
        # Gelişmiş hedef tespiti
        # 1. Kenar tespiti ile
        edges = cv2.Canny(gray, 30, 100)
        
        # 2. Morfolojik işlemler
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        # 3. Kontur tespiti
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        self.targets = []
        for i, cnt in enumerate(contours):
            area = cv2.contourArea(cnt)
            if 100 < area < 10000:  # Makul boyutta objeler
                x, y, w, h = cv2.boundingRect(cnt)
                
                # Hedef özelliklerini hesapla
                center_x = x + w//2
                center_y = y + h//2
                img_center_x = self.image.shape[1] // 2
                img_center_y = self.image.shape[0] // 2
                
                # Mesafe simülasyonu (piksel boyutuna göre)
                distance = 5000 / max(w, h) if max(w, h) > 0 else 9999
                
                # Hız simülasyonu
                speed = np.random.randint(200, 600)
                
                # Tehdit seviyesi (merkeze yakınlık ve boyuta göre)
                dist_from_center = np.sqrt((center_x - img_center_x)**2 + 
                                          (center_y - img_center_y)**2)
                threat_level = max(1, min(5, int(5 - dist_from_center/200)))
                
                # Hedef tipi
                if w/h > 2:
                    target_type = "CRUISE"
                elif area > 2000:
                    target_type = "BOMBER"
                else:
                    target_type = "FIGHTER"
                
                target = Target(
                    x=x, y=y, width=w, height=h,
                    distance=distance, speed=speed,
                    type=target_type, threat_level=threat_level,
                    tracking_id=f"TGT-{i+1:03d}"
                )
                
                # En yakın hedefi kilitle
                if i == 0:
                    target.locked = True
                    
                self.targets.append(target)
                
    def draw_hud_elements(self, img):
        """Tüm HUD elementlerini çiz"""
        overlay = img.copy()
        h, w = img.shape[:2]
        
        # 1. MERKEZ CROSSHAIR
        self.draw_crosshair(overlay, w//2, h//2)
        
        # 2. YAPAY UFUK
        self.draw_artificial_horizon(overlay)
        
        # 3. HIZ VE İRTİFA GÖSTERGELERİ
        self.draw_flight_data(overlay)
        
        # 4. RADAR TARAMASI
        self.draw_radar_scan(overlay)
        
        # 5. HEDEFLERİ ÇİZ
        self.draw_targets(overlay)
        
        # 6. SİLAH SİSTEMİ
        self.draw_weapon_system(overlay)
        
        # 7. G-FORCE GÖSTERGESİ
        self.draw_g_meter(overlay)
        
        # 8. HEADING COMPASS
        self.draw_compass(overlay)
        
        # 9. UYARI SİSTEMİ
        self.draw_warnings(overlay)
        
        # Transparanlık uygula
        result = cv2.addWeighted(img, 0.6, overlay, 0.4, 0)
        
        return result
    
    def draw_crosshair(self, img, cx, cy):
        """Merkez nişangahını çiz"""
        # Ana crosshair
        cv2.line(img, (cx-30, cy), (cx-10, cy), self.hud_color_primary, 2)
        cv2.line(img, (cx+10, cy), (cx+30, cy), self.hud_color_primary, 2)
        cv2.line(img, (cx, cy-30), (cx, cy-10), self.hud_color_primary, 2)
        cv2.line(img, (cx, cy+10), (cx, cy+30), self.hud_color_primary, 2)
        
        # Merkez daire
        cv2.circle(img, (cx, cy), 8, self.hud_color_primary, 1)
        cv2.circle(img, (cx, cy), 2, self.hud_color_primary, -1)
        
        # Menzil halkaları
        for r in [50, 100, 150]:
            cv2.circle(img, (cx, cy), r, self.hud_color_primary, 1)
            
    def draw_artificial_horizon(self, img):
        """Yapay ufuk çizgisi"""
        h, w = img.shape[:2]
        cx, cy = w//2, h//2
        
        if self.horizon_line is not None:
            x1, y1, x2, y2 = self.horizon_line
            
            # Ufuk çizgisi
            cv2.line(img, (0, y1), (w, y2), self.hud_color_primary, 2)
            
            # Pitch ladder (yunuslama merdiveni)
            for i in range(-30, 31, 10):
                if i == 0:
                    continue
                offset = int(i * 5)
                y_pos = cy + offset
                
                if 0 < y_pos < h:
                    if i > 0:
                        # Pozitif pitch
                        cv2.line(img, (cx-40, y_pos), (cx-20, y_pos), self.hud_color_primary, 1)
                        cv2.line(img, (cx+20, y_pos), (cx+40, y_pos), self.hud_color_primary, 1)
                    else:
                        # Negatif pitch (kesikli)
                        for x in range(cx-40, cx-20, 5):
                            cv2.line(img, (x, y_pos), (x+3, y_pos), self.hud_color_primary, 1)
                        for x in range(cx+20, cx+40, 5):
                            cv2.line(img, (x, y_pos), (x+3, y_pos), self.hud_color_primary, 1)
                    
                    # Derece değeri
                    cv2.putText(img, str(abs(i)), (cx-60, y_pos+5),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.3, self.hud_color_primary, 1)
                              
    def draw_flight_data(self, img):
        """Uçuş verilerini göster"""
        h, w = img.shape[:2]
        
        # SOL TARAF - HIZ
        y_start = h//2 - 100
        
        # Hız kutusu
        cv2.rectangle(img, (20, y_start), (120, y_start + 200), self.hud_color_primary, 1)
        cv2.rectangle(img, (20, y_start + 90), (120, y_start + 110), self.hud_color_primary, 2)
        
        # Hız değerleri
        for i in range(-5, 6):
            speed_val = self.flight_data.speed + (i * 10)
            y_pos = y_start + 100 + (i * 18)
            if y_start < y_pos < y_start + 200:
                if i == 0:
                    cv2.putText(img, f"{speed_val:03d}", (30, y_pos),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.hud_color_primary, 2)
                else:
                    cv2.putText(img, f"{speed_val:03d}", (40, y_pos),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.hud_color_primary, 1)
        
        # Hız etiketi
        cv2.putText(img, "KIAS", (45, y_start - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.hud_color_primary, 1)
        
        # Mach sayısı
        mach = self.flight_data.speed / 660
        cv2.putText(img, f"M {mach:.2f}", (35, y_start + 220),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.hud_color_primary, 1)
        
        # SAĞ TARAF - İRTİFA
        x_start = w - 120
        
        # İrtifa kutusu
        cv2.rectangle(img, (x_start, y_start), (w-20, y_start + 200), self.hud_color_primary, 1)
        cv2.rectangle(img, (x_start, y_start + 90), (w-20, y_start + 110), self.hud_color_primary, 2)
        
        # İrtifa değerleri
        for i in range(-5, 6):
            alt_val = self.flight_data.altitude + (i * 500)
            y_pos = y_start + 100 + (i * 18)
            if y_start < y_pos < y_start + 200:
                if i == 0:
                    cv2.putText(img, f"{alt_val:05d}", (x_start+5, y_pos),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.hud_color_primary, 2)
                else:
                    cv2.putText(img, f"{alt_val:05d}", (x_start+10, y_pos),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.3, self.hud_color_primary, 1)
        
        # İrtifa etiketi
        cv2.putText(img, "ALT", (x_start+25, y_start - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.hud_color_primary, 1)
        
        # Radar altimetre
        cv2.putText(img, f"R {np.random.randint(800, 1200)}", (x_start+10, y_start + 220),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.hud_color_primary, 1)
                   
    def draw_radar_scan(self, img):
        """Radar tarama animasyonu"""
        h, w = img.shape[:2]
        
        # Radar ekranı (sol üst köşe)
        radar_cx, radar_cy = 100, 100
        radar_r = 60
        
        # Radar arka plan
        cv2.circle(img, (radar_cx, radar_cy), radar_r, self.hud_color_primary, 1)
        cv2.circle(img, (radar_cx, radar_cy), radar_r//2, self.hud_color_primary, 1)
        cv2.circle(img, (radar_cx, radar_cy), 2, self.hud_color_primary, -1)
        
        # Tarama çizgisi
        self.scan_angle = (self.scan_angle + 5) % 360
        end_x = int(radar_cx + radar_r * np.cos(np.radians(self.scan_angle)))
        end_y = int(radar_cy + radar_r * np.sin(np.radians(self.scan_angle)))
        cv2.line(img, (radar_cx, radar_cy), (end_x, end_y), self.hud_color_primary, 1)
        
        # Radar üzerinde hedefler
        for target in self.targets[:5]:  # En fazla 5 hedef göster
            # Hedefi radar koordinatlarına dönüştür
            rel_x = (target.x - w//2) / (w//2) * radar_r
            rel_y = (target.y - h//2) / (h//2) * radar_r
            
            # Radar sınırları içinde tut
            dist = np.sqrt(rel_x**2 + rel_y**2)
            if dist > radar_r:
                rel_x = rel_x / dist * radar_r * 0.9
                rel_y = rel_y / dist * radar_r * 0.9
                
            target_x = int(radar_cx + rel_x)
            target_y = int(radar_cy + rel_y)
            
            color = self.hud_color_warning if target.locked else self.hud_color_info
            cv2.rectangle(img, (target_x-2, target_y-2), (target_x+2, target_y+2), color, -1)
            
        # Radar bilgileri
        cv2.putText(img, f"RNG {self.flight_data.radar_range}nm", (radar_cx-30, radar_cy+80),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.hud_color_primary, 1)
                   
    def draw_targets(self, img):
        """Hedefleri çiz"""
        for target in self.targets:
            color = self.hud_color_warning if target.locked else self.hud_color_info
            thickness = 2 if target.locked else 1
            
            # Hedef kutusu
            if target.locked:
                # Kilitli hedef - elmas şekli
                points = np.array([
                    [target.x + target.width//2, target.y - 10],
                    [target.x + target.width + 10, target.y + target.height//2],
                    [target.x + target.width//2, target.y + target.height + 10],
                    [target.x - 10, target.y + target.height//2]
                ], np.int32)
                cv2.polylines(img, [points], True, color, thickness)
                
                # Kilitlenme animasyonu
                if self.frame_count % 10 < 5:
                    cv2.circle(img, (target.x + target.width//2, target.y + target.height//2),
                             max(target.width, target.height)//2 + 20, color, 1)
            else:
                # Normal hedef kutusu
                cv2.rectangle(img, (target.x, target.y),
                            (target.x + target.width, target.y + target.height),
                            color, thickness)
            
            # Hedef bilgileri
            info_y = target.y - 20
            
            # Hedef tipi ve ID
            cv2.putText(img, f"{target.tracking_id}", (target.x, info_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
            
            # Hedef mesafe ve hız
            cv2.putText(img, f"{target.distance:.0f}m", (target.x, info_y - 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
            cv2.putText(img, f"{target.speed:.0f}kt", (target.x, info_y - 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
            
            # Tehdit seviyesi
            for i in range(target.threat_level):
                cv2.circle(img, (target.x + target.width + 15 + i*8, target.y + 10),
                          3, self.hud_color_warning, -1)
                          
            # Hedef tipi sembolü
            if target.type == "FIGHTER":
                symbol = "▼"
            elif target.type == "BOMBER":
                symbol = "■"
            else:
                symbol = "►"
            cv2.putText(img, symbol, (target.x - 15, target.y + target.height//2),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                       
    def draw_weapon_system(self, img):
        """Silah sistemi göstergesi"""
        h, w = img.shape[:2]
        
        # Silah durumu (alt merkez)
        weapon_y = h - 100
        weapon_x = w // 2
        
        # Ana mod
        cv2.putText(img, f"MASTER MODE: {self.flight_data.master_mode}",
                   (weapon_x - 80, weapon_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.hud_color_primary, 1)
        
        # Seçili silah
        cv2.putText(img, f"WPN: {self.flight_data.weapons}",
                   (weapon_x - 60, weapon_y + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.hud_color_primary, 1)
        
        # Mermi sayısı (M61A1 Vulcan)
        cv2.putText(img, "GUN 510", (weapon_x - 30, weapon_y + 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.hud_color_primary, 1)
        
        # Füze durumu
        missiles = ["AIM-9X", "AIM-120C", "AGM-65"]
        for i, missile in enumerate(missiles):
            x_pos = weapon_x - 100 + i * 70
            count = np.random.randint(0, 5)
            color = self.hud_color_primary if count > 0 else (100, 100, 100)
            cv2.putText(img, f"{missile}: {count}", (x_pos, weapon_y + 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
                       
    def draw_g_meter(self, img):
        """G-Force göstergesi"""
        h, w = img.shape[:2]
        
        # Konum (sağ alt)
        g_x = w - 150
        g_y = h - 150
        
        # G değeri
        self.flight_data.g_force = 1.0 + np.sin(self.frame_count * 0.1) * 2
        
        # Arka plan kutu
        cv2.rectangle(img, (g_x, g_y), (g_x + 100, g_y + 100), self.hud_color_primary, 1)
        
        # G skalası
        for i in range(-3, 10):
            y_pos = g_y + 90 - (i + 3) * 6
            if i == 1:
                cv2.line(img, (g_x + 10, y_pos), (g_x + 30, y_pos), self.hud_color_primary, 2)
            elif i % 3 == 0:
                cv2.line(img, (g_x + 10, y_pos), (g_x + 25, y_pos), self.hud_color_primary, 1)
                cv2.putText(img, str(i), (g_x + 35, y_pos + 3),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, self.hud_color_primary, 1)
            else:
                cv2.line(img, (g_x + 15, y_pos), (g_x + 20, y_pos), self.hud_color_primary, 1)
        
        # Mevcut G değeri
        g_indicator_y = int(g_y + 90 - (self.flight_data.g_force + 3) * 6)
        color = self.hud_color_warning if abs(self.flight_data.g_force - 1.0) > 4 else self.hud_color_primary
        cv2.line(img, (g_x + 5, g_indicator_y), (g_x + 35, g_indicator_y), color, 2)
        
        # G değeri yazısı
        cv2.putText(img, f"{self.flight_data.g_force:.1f}G", (g_x + 60, g_indicator_y + 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                   
    def draw_compass(self, img):
        """Pusula göstergesi"""
        h, w = img.shape[:2]
        
        # Üst merkez
        compass_y = 50
        compass_x = w // 2
        
        # Pusula çizgisi
        cv2.line(img, (compass_x - 150, compass_y), (compass_x + 150, compass_y),
                self.hud_color_primary, 1)
        
        # Heading değerleri
        for i in range(-60, 61, 10):
            heading_val = (self.flight_data.heading + i) % 360
            x_pos = compass_x + i * 2
            
            if i == 0:
                # Mevcut heading
                cv2.line(img, (x_pos, compass_y - 10), (x_pos, compass_y + 10),
                        self.hud_color_primary, 2)
                cv2.putText(img, f"{heading_val:03d}", (x_pos - 15, compass_y - 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.hud_color_primary, 2)
            else:
                cv2.line(img, (x_pos, compass_y - 5), (x_pos, compass_y + 5),
                        self.hud_color_primary, 1)
                if i % 30 == 0:
                    cv2.putText(img, f"{heading_val:03d}", (x_pos - 10, compass_y + 20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, self.hud_color_primary, 1)
        
        # Yön işaretleri
        cv2.putText(img, "HDG", (compass_x - 20, compass_y - 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.hud_color_primary, 1)
                   
    def draw_warnings(self, img):
        """Uyarı mesajları"""
        h, w = img.shape[:2]
        warning_y = h - 50
        
        warnings = []
        
        # Yakıt uyarısı
        if self.flight_data.fuel < 30:
            warnings.append(("FUEL LOW", self.hud_color_warning))
        
        # Kilitlenme uyarısı
        if any(t.locked for t in self.targets):
            if self.frame_count % 20 < 10:
                warnings.append(("LOCK", self.hud_color_warning))
        
        # Sistem durumu
        if self.frame_count % 100 < 50:
            warnings.append(("SYSTEM OK", self.hud_color_primary))
        
        # Uyarıları göster
        for i, (text, color) in enumerate(warnings):
            x_pos = 50 + i * 150
            cv2.putText(img, text, (x_pos, warning_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                       
    def update_frame(self):
        """Frame güncelleme"""
        self.frame_count += 1
        
        # Uçuş verilerini güncelle (simülasyon)
        self.flight_data.altitude += np.random.randint(-50, 51)
        self.flight_data.speed += np.random.randint(-5, 6)
        self.flight_data.heading = (self.flight_data.heading + np.random.randint(-2, 3)) % 360
        self.flight_data.fuel = max(0, self.flight_data.fuel - 0.1)
        
        # Hedefleri güncelle
        for target in self.targets:
            target.x += np.random.randint(-2, 3)
            target.y += np.random.randint(-2, 3)
            target.distance = max(500, target.distance + np.random.randint(-100, 101))
            
    def process_and_display(self):
        """Ana işleme ve gösterme fonksiyonu"""
        self.load_and_process_image()
        self.detect_horizon()
        self.detect_targets()
        
        # Statik görüntü için tek frame göster
        result = self.draw_hud_elements(self.image)
        
        # Matplotlib ile göster
        plt.figure(figsize=(16, 9))
        plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        plt.title("F-16 Advanced HUD System Simulation", fontsize=16, color='green')
        plt.axis('off')
        
        # HUD bilgi paneli
        info_text = f"""
        AIRCRAFT: F-16C Block 52+
        MISSION: CAP (Combat Air Patrol)
        TIME: {datetime.now().strftime('%H:%M:%S')}
        FUEL: {self.flight_data.fuel}%
        TARGETS: {len(self.targets)}
        """
        plt.text(0.02, 0.98, info_text, transform=plt.gca().transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='black', alpha=0.7),
                color='green')
        
        plt.tight_layout()
        plt.savefig('f16_hud_result.png', dpi=150, bbox_inches='tight', 
                   facecolor='black')
        plt.show()
        
        return result
        
    def create_animated_display(self, duration=10):
        """Animasyonlu HUD gösterimi"""
        frames = []
        
        print("Animasyon hazırlanıyor...")
        for i in range(duration * 10):  # 10 FPS
            self.update_frame()
            frame = self.draw_hud_elements(self.image.copy())
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
        print(f"{len(frames)} frame hazırlandı.")
        
        # Animasyonu göster
        fig, ax = plt.subplots(figsize=(16, 9))
        ax.axis('off')
        
        im = ax.imshow(frames[0])
        
        def update(frame_num):
            im.set_array(frames[frame_num % len(frames)])
            return [im]
        
        ani = FuncAnimation(fig, update, frames=len(frames),
                          interval=100, blit=True, repeat=True)
        
        plt.title("F-16 HUD System - Live Simulation", fontsize=16, color='green')
        plt.tight_layout()
        plt.show()
        
        return ani

def main():
    """Ana fonksiyon"""
    print("=" * 60)
    print("F-16 ADVANCED HUD SIMULATION SYSTEM")
    print("=" * 60)
    
    # HUD sistemini başlat
    hud = AdvancedF16HUD(image_path='hor.jfif')  # Görüntü yoksa otomatik oluşturulur
    
    # Statik HUD gösterimi
    print("\n[1] Görüntü işleniyor...")
    print("[2] Ufuk çizgisi tespit ediliyor...")
    print("[3] Hedefler taranıyor...")
    print("[4] HUD elementleri oluşturuluyor...")
    
    result = hud.process_and_display()
    
    print("\n[✓] HUD simülasyonu tamamlandı!")
    print("\nSistem Özellikleri:")
    print("- Gerçekçi F-16 HUD arayüzü")
    print("- Çoklu hedef takip sistemi")
    print("- Radar tarama animasyonu")
    print("- Yapay ufuk göstergesi")
    print("- G-Force ölçer")
    print("- Silah sistemi durumu")
    print("- Dinamik uyarı sistemi")
    
    # Opsiyonel: Animasyonlu versiyon
    # print("\nAnimasyonlu versiyonu görmek ister misiniz? (y/n)")
    # if input().lower() == 'y':
    #     hud.create_animated_display(duration=5)
    
    return result

if __name__ == "__main__":
    main()
import sys
import asyncio
import threading
from functools import partial
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, 
    QHBoxLayout, QLabel, QProgressBar, QPushButton, 
    QFrame, QSizePolicy, QTextEdit
)
from PySide6.QtCore import (
    QObject, QThread, Signal, QTimer, Qt
)
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtGui import QColor, QFont, QPixmap, QImage
from mavsdk import System
from mavsdk.telemetry import FlightMode
import cv2
import numpy as np

# --- 1. HTML/JavaScript Map Template ---

MAP_HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Drone Map</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
    <style>
        body, html { margin: 0; padding: 0; height: 100%; width: 100%; overflow: hidden; }
        #map { height: 100%; width: 100%; }
        .drone-icon-1 {
            background-color: #007bff;
            border-radius: 50%;
            border: 3px solid #fff;
            color: white;
            text-align: center;
            line-height: 24px;
            font-weight: bold;
            width: 24px;
            height: 24px;
            box-shadow: 0 0 5px rgba(0, 0, 0, 0.5);
        }
        .drone-icon-2 {
            background-color: #28a745;
            border-radius: 50%;
            border: 3px solid #fff;
            color: white;
            text-align: center;
            line-height: 24px;
            font-weight: bold;
            width: 24px;
            height: 24px;
            box-shadow: 0 0 5px rgba(0, 0, 0, 0.5);
        }
    </style>
</head>
<body>
    <div id="map"></div>
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <script>
        const initialLat = 23.1766;
        const initialLon = 80.0261;
        
        const map = L.map('map').setView([initialLat, initialLon], 16);

        L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
            maxZoom: 19,
            attribution: 'Map data &copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
        }).addTo(map);

        const droneIcon1 = L.divIcon({
            className: 'custom-icon',
            html: '<div class="drone-icon-1">1</div>',
            iconSize: [30, 30],
            iconAnchor: [15, 15]
        });
        
        const droneIcon2 = L.divIcon({
            className: 'custom-icon',
            html: '<div class="drone-icon-2">2</div>',
            iconSize: [30, 30],
            iconAnchor: [15, 15]
        });

        let droneMarker1 = L.marker([initialLat, initialLon], {icon: droneIcon1}).addTo(map);
        let trajectoryPoints1 = [];
        let polyline1 = L.polyline(trajectoryPoints1, {color: '#007bff', weight: 3}).addTo(map);
        let lastLat1 = initialLat;
        let lastLon1 = initialLon;
        let hasValidPosition1 = false;
        
        let droneMarker2 = L.marker([initialLat + 0.001, initialLon + 0.001], {icon: droneIcon2}).addTo(map);
        let trajectoryPoints2 = [];
        let polyline2 = L.polyline(trajectoryPoints2, {color: '#28a745', weight: 3}).addTo(map);
        let lastLat2 = initialLat + 0.001;
        let lastLon2 = initialLon + 0.001;
        let hasValidPosition2 = false;
        
        function updateDrone1Position(lat, lon) {
            if (lat === lastLat1 && lon === lastLon1) {
                return; 
            }
            
            const newLatLon = [lat, lon];
            droneMarker1.setLatLng(newLatLon);
            trajectoryPoints1.push(newLatLon);
            polyline1.setLatLngs(trajectoryPoints1);
            
            if (!hasValidPosition1) {
                map.setView(newLatLon, 16);
                hasValidPosition1 = true;
            } else {
                map.panTo(newLatLon, {animate: true, duration: 0.5});
            }
            
            lastLat1 = lat;
            lastLon1 = lon;
        }
        
        function updateDrone2Position(lat, lon) {
            if (lat === lastLat2 && lon === lastLon2) {
                return; 
            }
            
            const newLatLon = [lat, lon];
            droneMarker2.setLatLng(newLatLon);
            trajectoryPoints2.push(newLatLon);
            polyline2.setLatLngs(trajectoryPoints2);
            
            if (!hasValidPosition2 && !hasValidPosition1) {
                map.setView(newLatLon, 16);
            }
            hasValidPosition2 = true;
            
            lastLat2 = lat;
            lastLon2 = lon;
        }
        
        function fitBothDrones() {
            if (trajectoryPoints1.length > 0 && trajectoryPoints2.length > 0) {
                const bounds = L.latLngBounds([...trajectoryPoints1, ...trajectoryPoints2]);
                map.fitBounds(bounds, {padding: [50, 50]});
            } else if (trajectoryPoints1.length > 0) {
                const bounds = L.latLngBounds(trajectoryPoints1);
                map.fitBounds(bounds, {padding: [50, 50]});
            } else if (trajectoryPoints2.length > 0) {
                const bounds = L.latLngBounds(trajectoryPoints2);
                map.fitBounds(bounds, {padding: [50, 50]});
            }
        }
    </script>
</body>
</html>
"""


class VideoWorker(QObject):
    """Manages video stream from a drone camera using OpenCV."""
    frame_ready = Signal(QImage)
    
    def __init__(self, drone_id, video_source, parent=None):
        super().__init__(parent)
        self.drone_id = drone_id
        self.video_source = video_source
        self.running = False
        self.cap = None
        
    def run(self):
        """Run the video capture loop."""
        self.running = True
        self.cap = cv2.VideoCapture(self.video_source)
        
        if not self.cap.isOpened():
            print(f"[Drone {self.drone_id}] Failed to open video source: {self.video_source}")
            return
            
        print(f"[Drone {self.drone_id}] Video source opened successfully")
            
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = frame_rgb.shape
                bytes_per_line = ch * w
                
                qt_image = QImage(frame_rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
                self.frame_ready.emit(qt_image)
            else:
                self.cap.release()
                self.cap = cv2.VideoCapture(self.video_source)
                
            QThread.msleep(33)  # ~30 FPS
            
        if self.cap:
            self.cap.release()
    
    def stop(self):
        """Stop the video capture."""
        self.running = False


class DroneWorker(QObject):
    """Manages the MavSDK connection and telemetry reading."""

    connection_status = Signal(int, str, str)  # (drone_id, status_text, color)
    position_update = Signal(int, float, float)  # (drone_id, latitude, longitude)
    telemetry_update = Signal(int, str, str)  # (drone_id, key, value)
    log_message = Signal(str)  # For debug console
    
    def __init__(self, drone_id, connection_string, system_id=None, parent=None):
        super().__init__(parent)
        self.drone_id = drone_id
        self.connection_string = connection_string
        self.target_system_id = system_id  # MAVLink system ID to filter
        self.drone = System()
        self.running = True
        self.connected = False
        self.has_gps_lock = False
        self.loop = None
        self.telemetry_tasks = []
        self.actual_system_id = None  # Store the actual system ID we connect to

    def run_async_loop(self):
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(self.drone_main())
        except asyncio.CancelledError:
            self.log(f"Worker loop cancelled")
        except Exception as e:
            self.log(f"Async loop error: {e}")
        finally:
            self.loop.close()

    def log(self, message):
        """Send log message to UI."""
        full_msg = f"[Drone {self.drone_id}] {message}"
        print(full_msg)
        self.log_message.emit(full_msg)

    async def drone_main(self):
        try:
            await self._connect_to_drone()
        except asyncio.CancelledError:
            return

        if self.connected:
            # Get the actual system ID
            await self.get_system_id()
            
            # Wait for GPS lock before starting position updates
            await self.wait_for_gps_lock()
            
            self.telemetry_tasks = [
                self.loop.create_task(self.position_updater()),
                self.loop.create_task(self.health_updater()),
                self.loop.create_task(self.battery_updater()),
                self.loop.create_task(self.flight_mode_updater()),
                self.loop.create_task(self.gps_info_updater()),
            ]
            await asyncio.gather(*self.telemetry_tasks)

    async def get_system_id(self):
        """Get and log the actual system ID we're connected to."""
        try:
            # Try to get system ID from the info
            async for info in self.drone.info.get_identification():
                self.actual_system_id = info.hardware_uid
                self.log(f"Connected to system with UID: {info.hardware_uid}")
                break
        except Exception as e:
            self.log(f"Could not get system identification: {e}")

    async def _connect_to_drone(self):
        """Attempts to connect to the drone."""
        try:
            self.connection_status.emit(self.drone_id, "Connecting...", "orange")
            
            # Add system_id to connection string if specified
            conn_str = self.connection_string
            if self.target_system_id:
                # Add system_id parameter to connection string
                separator = '&' if '?' in conn_str else '?'
                conn_str = f"{conn_str}{separator}system_id={self.target_system_id}"
                self.log(f"Connecting to {conn_str}")
            else:
                self.log(f"Connecting to {conn_str}")
            
            await asyncio.wait_for(
                self.drone.connect(system_address=conn_str),
                timeout=15.0
            )

            self.log("Waiting for connection state...")
            async for state in self.drone.core.connection_state():
                if state.is_connected:
                    self.connected = True
                    self.connection_status.emit(self.drone_id, "Connected", "green")
                    self.log("MAVSDK Connected successfully!")
                    break
                
        except asyncio.TimeoutError:
            self.log("Connection timeout - check serial port and baud rate")
            self.connection_status.emit(self.drone_id, "Connection Timeout", "red")
            raise asyncio.CancelledError("Connection failed.")
        except Exception as e:
            self.log(f"Connection error: {e}")
            self.connection_status.emit(self.drone_id, f"Error: {e}", "red")
            raise asyncio.CancelledError("Connection failed.")
        
        if not self.connected:
            raise asyncio.CancelledError("Connection failed.")

    async def wait_for_gps_lock(self):
        """Wait for GPS to get a fix before showing position."""
        self.log("Waiting for GPS lock...")
        self.telemetry_update.emit(self.drone_id, "gps", "Acquiring...")
        
        try:
            timeout = 60  # Wait up to 60 seconds for GPS
            start_time = asyncio.get_event_loop().time()
            
            async for health in self.drone.telemetry.health():
                if not self.running:
                    return
                    
                if health.is_global_position_ok:
                    self.has_gps_lock = True
                    self.log("GPS lock acquired!")
                    self.telemetry_update.emit(self.drone_id, "gps", "GPS Fix")
                    break
                else:
                    elapsed = asyncio.get_event_loop().time() - start_time
                    if elapsed > timeout:
                        self.log("GPS lock timeout - continuing anyway")
                        self.telemetry_update.emit(self.drone_id, "gps", "No Fix (Timeout)")
                        break
                    
                    self.telemetry_update.emit(self.drone_id, "gps", f"Acquiring... ({int(elapsed)}s)")
                    await asyncio.sleep(1)
                    
        except Exception as e:
            self.log(f"GPS lock check failed: {e}")
            self.telemetry_update.emit(self.drone_id, "gps", "Check Failed")

    async def position_updater(self):
        """Continuously updates position."""
        try:
            self.log("Starting position updates...")
            async for position in self.drone.telemetry.position():
                if not self.running:
                    return
                    
                # Only update if we have valid coordinates
                if position.latitude_deg and position.longitude_deg:
                    # Check if position is not the default (0, 0) or invalid
                    if abs(position.latitude_deg) > 0.0001 and abs(position.longitude_deg) > 0.0001:
                        self.position_update.emit(
                            self.drone_id,
                            position.latitude_deg,
                            position.longitude_deg
                        )
                        
                        # Log first valid position
                        if not hasattr(self, '_first_pos_logged'):
                            self.log(f"First position: {position.latitude_deg:.6f}, {position.longitude_deg:.6f}, Alt: {position.relative_altitude_m:.1f}m")
                            self._first_pos_logged = True
                            
        except Exception as e:
            self.log(f"Position telemetry stream failed: {e}")
        
    async def health_updater(self):
        """Updates GPS health status."""
        try:
            async for health in self.drone.telemetry.health():
                if not self.running:
                    return
                status = "GPS Fix" if health.is_global_position_ok else "No Fix"
                self.telemetry_update.emit(self.drone_id, "gps", status)
                await asyncio.sleep(1.0)
        except Exception as e:
            self.log(f"Health telemetry stream failed: {e}")

    async def battery_updater(self):
        """Updates battery status."""
        try:
            self.log("Starting battery updates...")
            async for battery in self.drone.telemetry.battery():
                if not self.running:
                    return
                    
                percent = battery.remaining_percent * 100
                voltage = battery.voltage_v
                
                # Log first battery reading
                if not hasattr(self, '_first_battery_logged'):
                    self.log(f"First battery reading: {percent:.1f}%, {voltage:.2f}V")
                    self._first_battery_logged = True
                
                self.telemetry_update.emit(self.drone_id, "battery", f"{percent:.1f}%")
                self.telemetry_update.emit(self.drone_id, "voltage", f"{voltage:.2f}V")
                await asyncio.sleep(1.0)
                
        except Exception as e:
            self.log(f"Battery telemetry stream failed: {e}")
            self.log("Check if battery telemetry is enabled in your autopilot")

    async def flight_mode_updater(self):
        """Updates current flight mode."""
        try:
            async for mode in self.drone.telemetry.flight_mode():
                if not self.running:
                    return
                mode_name = str(mode).split('.')[-1]
                self.telemetry_update.emit(self.drone_id, "mode", mode_name)
                await asyncio.sleep(1.0)
        except Exception as e:
            self.log(f"Flight mode telemetry stream failed: {e}")
    
    async def gps_info_updater(self):
        """Updates GPS satellite information."""
        try:
            async for gps_info in self.drone.telemetry.gps_info():
                if not self.running:
                    return
                num_sats = gps_info.num_satellites
                
                # Log first GPS info
                if not hasattr(self, '_first_gps_logged'):
                    self.log(f"GPS satellites: {num_sats}")
                    self._first_gps_logged = True
                
                self.telemetry_update.emit(self.drone_id, "satellites", f"{num_sats} sats")
                await asyncio.sleep(2.0)
        except Exception as e:
            self.log(f"GPS info stream failed: {e}")
            
    def stop(self):
        """Stops all running async tasks and the event loop."""
        self.running = False
        if self.loop and self.loop.is_running():
            self.log("Stopping worker tasks...")
            for task in self.telemetry_tasks:
                if not task.done():
                    task.cancel()
            for task in asyncio.all_tasks(self.loop):
                if not task.done():
                    task.cancel()


class DronePanel(QWidget):
    """A panel widget that displays telemetry and video for a single drone."""
    def __init__(self, drone_id, parent=None):
        super().__init__(parent)
        self.drone_id = drone_id
        self.setup_ui()
        
    def setup_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)
        
        # Title
        title_label = QLabel(f"Drone {self.drone_id}")
        title_font = QFont("Inter", 16)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        if self.drone_id == 1:
            title_label.setStyleSheet("QLabel { color: #007bff; }")
        else:
            title_label.setStyleSheet("QLabel { color: #28a745; }")
        
        main_layout.addWidget(title_label)
        
        # Video Feed
        video_frame = QFrame()
        video_frame.setFrameShape(QFrame.Shape.StyledPanel)
        video_frame.setLineWidth(2)
        video_frame.setMinimumHeight(200)
        
        video_layout = QVBoxLayout(video_frame)
        self.video_label = QLabel("Video Feed")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("QLabel { background-color: #2c3e50; color: white; }")
        self.video_label.setScaledContents(True)
        video_layout.addWidget(self.video_label)
        
        main_layout.addWidget(video_frame)
        
        # Telemetry Status
        status_frame = QFrame()
        status_frame.setFrameShape(QFrame.Shape.StyledPanel)
        status_frame.setLineWidth(2)
        
        status_layout = QVBoxLayout(status_frame)
        status_layout.setSpacing(10)
        
        self.connection_label = self._create_status_row(status_layout, "Connection:", "Disconnected", "red")
        self.gps_label = self._create_status_row(status_layout, "GPS Status:", "No Fix", "red")
        self.satellites_label = self._create_status_row(status_layout, "Satellites:", "0 sats", "black")
        self.mode_label = self._create_status_row(status_layout, "Flight Mode:", "N/A", "black")
        
        # Battery Section
        battery_group = QWidget()
        battery_layout = QVBoxLayout(battery_group)
        battery_layout.setContentsMargins(0, 0, 0, 0)
        
        self.battery_label = self._create_status_row(battery_layout, "Battery:", "N/A", "black")
        self.voltage_label = self._create_status_row(battery_layout, "Voltage:", "N/A", "black")
        
        self.battery_bar = QProgressBar()
        self.battery_bar.setTextVisible(False)
        self.battery_bar.setMaximum(100)
        self.battery_bar.setValue(0)
        self.battery_bar.setStyleSheet("""
            QProgressBar {
                border: 1px solid #ccc;
                border-radius: 5px;
                background-color: #e0e0e0;
            }
            QProgressBar::chunk {
                border-radius: 4px;
                background-color: #4CAF50;
            }
        """)
        battery_layout.addWidget(self.battery_bar)
        status_layout.addWidget(battery_group)
        
        main_layout.addWidget(status_frame)
        
    def _create_status_row(self, parent_layout, label_text, value_text, color):
        row_widget = QWidget()
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)
        
        label = QLabel(label_text)
        label.setFont(QFont("Inter", 10, QFont.Bold))
        row_layout.addWidget(label)
        
        value_label = QLabel(value_text)
        value_label.setFont(QFont("Inter", 10))
        self.set_label_color(value_label, color)
        row_layout.addWidget(value_label, alignment=Qt.AlignmentFlag.AlignRight)
        
        parent_layout.addWidget(row_widget)
        return value_label
    
    def set_label_color(self, label, color_name):
        if color_name == "green":
            color = "#28a745"
        elif color_name == "red":
            color = "#dc3545"
        elif color_name == "orange":
            color = "#ffc107"
        else:
            color = "black"
        label.setStyleSheet(f"QLabel {{ color: {color}; }}")
    
    def update_video_frame(self, qimage):
        """Update the video feed with a new frame."""
        pixmap = QPixmap.fromImage(qimage)
        scaled_pixmap = pixmap.scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.video_label.setPixmap(scaled_pixmap)


class DualDroneMapApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Dual Drone Tracker - Live Location & Video")
        self.resize(1600, 900)
        
        # ===== CONFIGURE YOUR DRONES HERE =====
        self.drone_configs = {
            1: {
                # IMPORTANT: Each drone MUST have:
                # 1. Different COM port OR same COM port with different system_id
                # 2. Different MAVLink system ID configured in the autopilot
                
                'connection': 'serial://COM5:57600',  # <-- Your first drone
                'system_id': 1,  # MAVLink system ID (set in autopilot)
                'video_source': 0  # 0 = first camera
            },
            2: {
                # OPTION 1: Different COM port (RECOMMENDED)
                'connection': 'serial://COM12:57600',  # <-- Your second drone
                'system_id': 2,  # Different system ID
                
                # OPTION 2: Same COM port with MAVProxy forwarding
                # If both drones are on COM5 but with different system IDs:
                # 'connection': 'serial://COM5:57600',
                # 'system_id': 2,  # Must be different from drone 1
                
                'video_source': 1  # 1 = second camera
            }
        }
        # ======================================
        
        self.drone_threads = {}
        self.drone_workers = {}
        self.video_threads = {}
        self.video_workers = {}
        self.drone_panels = {}
        
        self.setup_ui()
        
        # Auto-connect after UI is ready
        QTimer.singleShot(500, self.connect_all_drones)
        
    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)
        
        # Top section: Map
        map_frame = QFrame()
        map_frame.setFrameShape(QFrame.Shape.StyledPanel)
        map_frame.setLineWidth(2)
        
        map_layout = QVBoxLayout(map_frame)
        map_title = QLabel("Live Map - Both Drones")
        map_title.setFont(QFont("Inter", 14, QFont.Bold))
        map_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        map_layout.addWidget(map_title)
        
        self.map_widget = QWebEngineView()
        self.map_widget.setHtml(MAP_HTML_TEMPLATE)
        self.map_widget.setMinimumHeight(250)
        map_layout.addWidget(self.map_widget)
        
        main_layout.addWidget(map_frame, 2)
        
        # Middle section: Drone panels
        drones_layout = QHBoxLayout()
        
        for drone_id in [1, 2]:
            panel = DronePanel(drone_id)
            self.drone_panels[drone_id] = panel
            drones_layout.addWidget(panel)
        
        main_layout.addLayout(drones_layout, 3)
        
        # Debug console
        console_frame = QFrame()
        console_frame.setFrameShape(QFrame.Shape.StyledPanel)
        
        console_layout = QVBoxLayout(console_frame)
        console_label = QLabel("Debug Console")
        console_label.setFont(QFont("Inter", 10, QFont.Bold))
        console_layout.addWidget(console_label)
        
        self.debug_console = QTextEdit()
        self.debug_console.setReadOnly(True)
        self.debug_console.setMaximumHeight(100)
        self.debug_console.setStyleSheet("QTextEdit { background-color: #1e1e1e; color: #00ff00; font-family: Consolas, monospace; }")
        console_layout.addWidget(self.debug_console)
        
        main_layout.addWidget(console_frame)
        
        # Control buttons
        button_layout = QHBoxLayout()
        
        self.connect_all_btn = QPushButton("Disconnect All")
        self.connect_all_btn.setStyleSheet("""
            QPushButton {
                background-color: #dc3545;
                color: white;
                padding: 10px 20px;
                border-radius: 8px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #c82333;
            }
        """)
        self.connect_all_btn.clicked.connect(self.toggle_all_connections)
        button_layout.addWidget(self.connect_all_btn)
        
        self.fit_map_btn = QPushButton("Fit Map to Drones")
        self.fit_map_btn.setStyleSheet("""
            QPushButton {
                background-color: #007bff;
                color: white;
                padding: 10px 20px;
                border-radius: 8px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #0056b3;
            }
        """)
        self.fit_map_btn.clicked.connect(self.fit_map_to_drones)
        button_layout.addWidget(self.fit_map_btn)
        
        main_layout.addLayout(button_layout)
    
    def log_to_console(self, message):
        """Add message to debug console."""
        self.debug_console.append(message)
        # Auto-scroll to bottom
        self.debug_console.verticalScrollBar().setValue(
            self.debug_console.verticalScrollBar().maximum()
        )
    
    def connect_all_drones(self):
        """Connect to all configured drones."""
        self.log_to_console("=== Starting Connection Sequence ===")
        for drone_id, config in self.drone_configs.items():
            conn_info = f"{config['connection']}"
            if config.get('system_id'):
                conn_info += f" (System ID: {config['system_id']})"
            self.log_to_console(f"Drone {drone_id}: {conn_info}")
            
            self.connect_drone(
                drone_id,
                config['connection'],
                config['video_source'],
                config.get('system_id')
            )
    
    def connect_drone(self, drone_id, connection_string, video_source, system_id=None):
        """Connect to a specific drone and start its video feed."""
        # Start drone telemetry worker
        drone_thread = QThread()
        worker = DroneWorker(drone_id, connection_string, system_id)
        worker.moveToThread(drone_thread)
        
        drone_thread.started.connect(worker.run_async_loop)
        worker.connection_status.connect(self.handle_connection_status)
        worker.position_update.connect(self.update_map_position)
        worker.telemetry_update.connect(self.handle_telemetry_update)
        worker.log_message.connect(self.log_to_console)
        
        drone_thread.finished.connect(drone_thread.deleteLater)
        worker.destroyed.connect(drone_thread.quit)
        
        self.drone_threads[drone_id] = drone_thread
        self.drone_workers[drone_id] = worker
        
        drone_thread.start()
        
        # Start video worker
        video_thread = QThread()
        video_worker = VideoWorker(drone_id, video_source)
        video_worker.moveToThread(video_thread)
        
        video_thread.started.connect(video_worker.run)
        video_worker.frame_ready.connect(
            lambda img, did=drone_id: self.drone_panels[did].update_video_frame(img)
        )
        
        video_thread.finished.connect(video_thread.deleteLater)
        
        self.video_threads[drone_id] = video_thread
        self.video_workers[drone_id] = video_worker
        
        video_thread.start()
    
    def disconnect_drone(self, drone_id):
        """Disconnect a specific drone."""
        if drone_id in self.drone_workers:
            self.drone_workers[drone_id].stop()
            self.drone_threads[drone_id].quit()
            self.drone_threads[drone_id].wait(5000)
            del self.drone_workers[drone_id]
            del self.drone_threads[drone_id]
        
        if drone_id in self.video_workers:
            self.video_workers[drone_id].stop()
            self.video_threads[drone_id].quit()
            self.video_threads[drone_id].wait(2000)
            del self.video_workers[drone_id]
            del self.video_threads[drone_id]
        
        # Reset UI
        panel = self.drone_panels[drone_id]
        panel.connection_label.setText("Disconnected")
        panel.set_label_color(panel.connection_label, "red")
        panel.gps_label.setText("No Fix")
        panel.set_label_color(panel.gps_label, "red")
        panel.satellites_label.setText("0 sats")
        panel.mode_label.setText("N/A")
        panel.battery_label.setText("N/A")
        panel.voltage_label.setText("N/A")
        panel.battery_bar.setValue(0)
        panel.video_label.clear()
        panel.video_label.setText("Video Feed")
    
    def toggle_all_connections(self):
        """Toggle connection for all drones."""
        if len(self.drone_workers) > 0:
            self.log_to_console("=== Disconnecting All Drones ===")
            for drone_id in list(self.drone_workers.keys()):
                self.disconnect_drone(drone_id)
            self.connect_all_btn.setText("Connect All")
            self.connect_all_btn.setStyleSheet("""
                QPushButton {
                    background-color: #28a745;
                    color: white;
                    padding: 10px 20px;
                    border-radius: 8px;
                    font-weight: bold;
                }
                QPushButton:hover {
                    background-color: #218838;
                }
            """)
        else:
            self.connect_all_drones()
            self.connect_all_btn.setText("Disconnect All")
            self.connect_all_btn.setStyleSheet("""
                QPushButton {
                    background-color: #dc3545;
                    color: white;
                    padding: 10px 20px;
                    border-radius: 8px;
                    font-weight: bold;
                }
                QPushButton:hover {
                    background-color: #c82333;
                }
            """)
    
    def handle_connection_status(self, drone_id, text, color):
        """Updates the connection status label for a specific drone."""
        panel = self.drone_panels[drone_id]
        panel.connection_label.setText(text)
        panel.set_label_color(panel.connection_label, color)
    
    def update_map_position(self, drone_id, lat, lon):
        """Update the map with new drone position."""
        if self.map_widget.page():
            js_code = f"updateDrone{drone_id}Position({lat}, {lon});"
            self.map_widget.page().runJavaScript(js_code)
    
    def handle_telemetry_update(self, drone_id, key, value):
        """Handle telemetry updates for a specific drone."""
        panel = self.drone_panels[drone_id]
        
        if key == "gps":
            panel.gps_label.setText(value)
            if "Fix" in value:
                color = "green"
            elif "Acquiring" in value or "Waiting" in value:
                color = "orange"
            else:
                color = "red"
            panel.set_label_color(panel.gps_label, color)
            
        elif key == "satellites":
            panel.satellites_label.setText(value)
            
        elif key == "mode":
            panel.mode_label.setText(value)
            
        elif key == "voltage":
            panel.voltage_label.setText(value)
            
        elif key == "battery":
            try:
                percent = float(value.strip('%'))
                display_value = f"{int(percent)}%"
                panel.battery_label.setText(display_value)
                panel.battery_bar.setValue(int(percent))
                
                if percent > 50:
                    bar_color = "#4CAF50"
                elif percent > 20:
                    bar_color = "#ffc107"
                else:
                    bar_color = "#dc3545"
                    
                panel.battery_bar.setStyleSheet(f"""
                    QProgressBar {{
                        border: 1px solid #ccc;
                        border-radius: 5px;
                        background-color: #e0e0e0;
                    }}
                    QProgressBar::chunk {{
                        border-radius: 4px;
                        background-color: {bar_color};
                    }}
                """)
            except ValueError:
                pass
    
    def fit_map_to_drones(self):
        """Center the map to show both drones."""
        if self.map_widget.page():
            self.map_widget.page().runJavaScript("fitBothDrones();")
    
    def closeEvent(self, event):
        """Clean up when closing the application."""
        self.log_to_console("=== Shutting Down ===")
        for drone_id in list(self.drone_workers.keys()):
            self.disconnect_drone(drone_id)
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    try:
        from PySide6.QtWebEngineWidgets import QWebEngineView
    except ImportError:
        print("ERROR: QWebEngineView (from PySide6) is required but could not be imported.")
        print("Please ensure you have installed PySide6 and its web engine dependencies.")
        sys.exit(1)
    
    try:
        import cv2
    except ImportError:
        print("ERROR: OpenCV (cv2) is required but could not be imported.")
        print("Please install it using: pip install opencv-python")
        sys.exit(1)

    window = DualDroneMapApp()
    window.show()
    sys.exit(app.exec())
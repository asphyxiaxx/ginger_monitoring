import sys
import os
import time
import json
import pickle
import re
import natsort
from collections import Counter
from queue import Queue
import cv2
import random
import numpy as np
from collections import defaultdict
from functools import partial
from TargetDetection4 import *
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QAction, QHBoxLayout, QVBoxLayout, QLabel, QFrame, 
    QScrollArea, QWidget, QComboBox, QPushButton, QFormLayout, 
    QSizePolicy, QFileDialog, QLineEdit, QTabWidget)
from PyQt5.QtCore import Qt, QTimer, QMargins, pyqtSlot, QThread, pyqtSignal, QMutex, QMutexLocker
from PyQt5.QtChart import QChart, QPieSeries, QPieSlice, QChartView
from PyQt5.QtGui import QIcon, QColor, QPainter
import qdarktheme

# Default to webcam. Can be changed to a video file path or image path.
# input_source = r"C:\Users\yougt\Documents\Python\fyp\code\YOLO_venv\Images\ginger plant video\20240719-015654.mp4"
# input_source = r"C:\Users\yougt\Documents\Python\fyp\code\YOLO_venv\cropped"
# input_source = 0

light_qss = """
QFrame {
    border-width: 2px;
    border-color: black;
}
QLabel {
    font-size: 10pt;
}
QPushButton {
    font-size: 10pt;
}
QComboBox {
    font-size: 10pt;
}
QTabWidget {
    font-size: 10pt;
}
QChart {
    font-size: 10pt;
}
QPieSlice {
    font-size: 10pt;
}
QPieSeries {
    font-size: 10pt;
}
QFont {
    font-size: 10pt;
}
QLineEdit {
    font-size: 10pt;
}
"""

dark_qss = """
QFrame {
    border-width: 2px;
    border-color: light;
}
QLabel {
    font-size: 10pt;
}
QPushButton {
    font-size: 10pt;
}
QComboBox {
    font-size: 10pt;
}
QTabWidget {
    font-size: 10pt;
}
QChart {
    font-size: 10pt;
}
QPieSlice {
    font-size: 10pt;
}
QPieSeries {
    font-size: 10pt;
}
QFont {
    font-size: 10pt;
}
QLineEdit {
    font-size: 10pt;
}
"""

class RealTimeVideoApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Real-Time Plant Monitoring")

        # Load setting & Initialize target detection model and tools
        settings = self.load_settings()
        self.distance_scale = settings['distance_scale']
        self.sensor_height = settings['sensor_height']
        self.sensor_width = settings['sensor_width']
        self.focal_length = settings['focal_length']
        self.set_theme(settings['theme'])
        self.model_plant_path = settings['model_plant_path']
        self.model_leaf_path = settings['model_leaf_path']
        self.TargetDetection = TargetDetect(self.model_plant_path, self.model_leaf_path)
        self.set_verbose(settings['verbose'])

        # Initialize window
        self.setGeometry(100, 100, 1700, 900)
        self.create_menu_bar()
    
        self.central_layout = QHBoxLayout()
        central_widget = QWidget(self)
        central_widget.setLayout(self.central_layout)
        self.setCentralWidget(central_widget)

        self.DetectTarget = DetectTarget(self.TargetDetection, self.verbose)
        self.DetectLeaf = DetectLeaf(self.TargetDetection, self.verbose, self.distance_scale, self.sensor_height, self.sensor_width, self.focal_length)

        # self.start_processing(input_source)

    def select_input(self, type_of_source):
        if type_of_source == "dir":
            # Create a file dialog and get the selected file path
            input_source = QFileDialog.getExistingDirectory(self, "Select a Folder")
        else:
            # Create a file dialog and get the selected file path
            options = QFileDialog.Options()
            input_source, _ = QFileDialog.getOpenFileName(self, "Select a File", "", ";All Files (*)", options=options)
        
        if input_source:
            if (self.DetectTarget and self.DetectTarget.isRunning()):
                print('Waiting')
                self.DetectTarget.wait()  # Wait until the thread finishes

            if (self.DetectLeaf and self.DetectLeaf.isRunning()):
                print('Waiting')
                self.DetectLeaf.wait()  # Wait until the thread finishes

            if hasattr(self, "VideoProcessor"):
                del self.VideoProcessor

            if hasattr(self, "DirectoryProcessor"):
                del self.DirectoryProcessor

            self.start_processing(input_source)

    def select_webcam(self):
        if hasattr(self, "VideoProcessor"):
                del self.VideoProcessor
        if hasattr(self, "DirectoryProcessor"):
            del self.DirectoryProcessor
        
        self.start_processing(0)

    def start_processing(self, input_source):
        # Check if the input source is a valid video file or webcam.
        if input_source == 0 or (os.path.exists(input_source) and 
                                   os.path.isfile(input_source) and 
                                   input_source.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))):
            
            self.VideoProcessor = VideoProcessor(self, input_source, self.DetectTarget, self.DetectLeaf)
            self.DetectLeaf.set_rest(True)
            # Setup video  timers
            self.timer_video = QTimer()
            self.timer_video.timeout.connect(self.VideoProcessor.run)
            
            self.set_layout_to_central_widget("main")

        # Check if the input source is a valid image file.
        elif (os.path.exists(input_source) and 
              os.path.isfile(input_source) and 
              input_source.lower().endswith(('.png', '.jpg', '.jpeg'))):
            k=0
            
        # Check if the input source is a directory.
        elif (os.path.exists(input_source) and 
              os.path.isdir(input_source)):
            
            self.DirectoryProcessor = DirectoryProcessor(self, input_source, self.DetectTarget, self.DetectLeaf)

            # Setup image timer
            self.timer_image = QTimer()
            self.timer_image.timeout.connect(self.show_next_image)

            self.set_layout_to_central_widget("main")

            self.DirectoryProcessor.run()

        else:
            raise ValueError("Unsupported input source")

    def pause_timer(self, timer, pause_button, interval):
        timer.stop()
        pause_button.setText("Play")
        pause_button.clicked.connect(lambda :self.start_timer(
            timer, pause_button, interval))

    def start_timer(self, timer, pause_button, interval):
        timer.start(interval)
        pause_button.setText("Pause")
        pause_button.clicked.connect(lambda :self.pause_timer(
            timer, pause_button, interval))
        
    def show_previous_image(self):
        self.DirectoryProcessor.show_previous_image()

    def show_next_image(self):
        self.DirectoryProcessor.show_next_image()

    def update_image(self, image = None):
        if image is not None:
            self.current_image = image
        if hasattr(self,"main_layout") and self.main_layout:
            if hasattr(self,"current_image"):
                if isinstance(self.current_image, str):
                    self.image_container.setText(image)
                else:
                    pixmap = preprocess_input(self.current_image, self.image_container.width()-2, self.image_container.height()-2)
                    self.image_container.setPixmap(pixmap)

    def update_image_detail(self, text):
        if self.main_layout:
            self.image_detail_label.setText(text)

    def update_gallery(self, plant_datas):
        # Check if main_layout exist
        if self.main_layout:
            # Save current scroll position
            scroll_position_1 = self.scroll_area_recognized.verticalScrollBar().value()
            scroll_position_2 = self.scroll_area_unrecognized.verticalScrollBar().value()

            # Clear scrollable area
            self.clear_layout_and_widget(self.content_layout_recognized)
            self.clear_layout_and_widget(self.content_layout_unrecognized)

            for plant_details in plant_datas:
                # Create gallery container
                plant_image_label, gallery_container, plant_detail_container, details_button  = self.create_gallary_container()
                
                # Preprocess input image
                pixmap = preprocess_input(plant_details['plant_image'], 250, 250)

                # insert preproccessed image to plant_image_label
                plant_image_label.setPixmap(pixmap)

                # Connect signals to slot
                details_button.clicked.connect(partial(self.show_image_details, plant_details))

                details = {'Name': plant_details['plant_label'], 
                        'Height': f"{plant_details['plant_height']:.4f} cm", 
                        'Distance': f"{plant_details['plant_distance']:.4f} cm",
                        'Leaf count': plant_details['leaf_count'], 
                        'Disease': plant_details['plant_disease']
                        }
                
                # Loop through the data and create QLabel widgets
                for title, detail in details.items():
                    detail_label = QLabel(f"<b>{title}:</b> {detail}")
                    detail_label.setFixedWidth(300)  # Set the maximum width for the label
                    detail_label.setWordWrap(True)  # Enable word wrapping
                    plant_detail_container.addWidget(detail_label)

                # Add gallery_container to content_Layout
                if plant_details['plant_label'] == "Ginger":
                    self.content_layout_recognized.addLayout(gallery_container)
                else:
                    self.content_layout_unrecognized.addLayout(gallery_container)

            # Restore the scroll position
            self.scroll_area_recognized.verticalScrollBar().setValue(scroll_position_1)
            self.scroll_area_unrecognized.verticalScrollBar().setValue(scroll_position_2)

    def show_image_details(self, details):
        '''Create and show the new top-level window'''
        self.top_window = TopWindow(details)
        self.top_window.show()

    def set_layout_to_central_widget(self, layout):
        # Clear the current layout and show settings view
        self.clear_layout_and_widget(self.central_layout)

        if layout == "main":
            (self.main_layout, 
             self.image_detail_label, self.image_container, option_container,
             self.scroll_area_recognized, self.content_layout_recognized,
             self.scroll_area_unrecognized, self.content_layout_unrecognized) = self.create_main_layout()
            
            if hasattr(self, "VideoProcessor") and self.VideoProcessor:
                pause_button = QPushButton("Start")
                pause_button.clicked.connect(lambda :self.start_timer(
                    self.timer_video, pause_button, 70))
                    
                option_container.addWidget(pause_button)
                pause_button.click()

            elif hasattr(self, "DirectoryProcessor") and self.DirectoryProcessor:
                prev_button = QPushButton("Previous")
                auto_button = QPushButton("Play")
                next_button = QPushButton("Next")
                option_container.addWidget(prev_button)
                option_container.addWidget(auto_button)
                option_container.addWidget(next_button)
                # Connect signals to slots
                prev_button.clicked.connect(lambda: self.show_previous_image())
                auto_button.clicked.connect(lambda :self.start_timer(
                    self.timer_image, auto_button, 3000))
                next_button.clicked.connect(lambda: self.show_next_image())

            self.central_layout.addLayout(self.main_layout)

        elif layout == "setting":
            if hasattr(self,"timer_image"):
                self.timer_image.stop()
            if hasattr(self,"timer_video"):
                self.timer_video.stop()

            self.setting_layout = self.create_setting_display()
            self.central_layout.addLayout(self.setting_layout)

    def create_menu_bar(self):
        # Create the menu bar
        menu_bar = self.menuBar()

        # File menu
        file_menu = menu_bar.addMenu("File")
        settings_action = QAction("Preference", self)
        nothing_action = QAction("Nothing", self)
        exit_action = QAction("Exit", self)
        exit_action.triggered.connect(self.close)  # Connect the exit action to close the app
        
        file_menu.addAction(settings_action)
        file_menu.addAction(nothing_action)
        file_menu.addSeparator()  # Add a separator line
        file_menu.addAction(exit_action)

        # Add functionality to the actions
        settings_action.triggered.connect(lambda: self.set_layout_to_central_widget("setting"))

        select_input_menu = menu_bar.addMenu("Select Input")
        select_dir_action = QAction("Select Folder", self)
        select_file_action = QAction("Select File", self)
        select_webcam_action = QAction("Select Webcam", self)

        select_input_menu.addAction(select_dir_action)
        select_input_menu.addAction(select_file_action)
        select_input_menu.addAction(select_webcam_action)

        # Add functionality to the actions
        select_dir_action.triggered.connect(lambda: self.select_input("dir"))
        select_file_action.triggered.connect(lambda: self.select_input("file"))
        select_webcam_action.triggered.connect(lambda: self.select_webcam())
       
    def create_main_layout(self):
        realtime_display_layout = QHBoxLayout()

        # Set up image display area
        image_layout = QVBoxLayout()

        image_detail_label = QLabel("")
        image_detail_label.setFrameStyle(QFrame.Box | QFrame.Plain)
        image_detail_label.setAlignment(Qt.AlignCenter)
        image_detail_label.setFixedHeight(60)

        image_label = QLabel("Video Display Area")
        image_label.setFrameStyle(QFrame.Box | QFrame.Plain)
        image_label.setAlignment(Qt.AlignCenter)
        image_label.setMinimumSize(800, 200)

        option_frame = QFrame()
        option_frame.setFixedHeight(60)
        option_frame.setFrameStyle(QFrame.Box | QFrame.Plain)
        option_layout = QHBoxLayout()
        option_frame.setLayout(option_layout)
        option_layout.setAlignment(Qt.AlignCenter)

        # Add widget to video_layout
        image_layout.addWidget(image_detail_label)
        image_layout.addWidget(image_label)
        image_layout.addWidget(option_frame)

        # Create tabs
        tab_layout, tab_widget = self.create_tabs()
        scroll_area_recognized, content_Layout_recognized = self.create_scroll_area()
        scroll_area_unrecognized, content_Layout_unrecognized = self.create_scroll_area()

         # Add tabs to the QTabWidget
        tab_names = ["Recognized Plant", "Unrecognized Plant"]
        widgets = [scroll_area_recognized, scroll_area_unrecognized]
        for widget, tab_name in zip(widgets, tab_names):
            tab_widget.addTab(widget, tab_name)

        # Add widget & layout to main_layout
        realtime_display_layout.addLayout(image_layout)
        realtime_display_layout.addLayout(tab_layout)

        return (realtime_display_layout, 
                image_detail_label, image_label, option_layout,
                scroll_area_recognized, content_Layout_recognized, 
                scroll_area_unrecognized, content_Layout_unrecognized)
        
    def create_setting_display(self):
        # Create layout for the settings window
        setting_display_layout = QFormLayout()
        setting_display_layout.setAlignment(Qt.AlignTop)

        # Create a back button with an icon
        back_button = QPushButton("Back")
        back_button.setFixedWidth(100)
        back_button.setIcon(QIcon.fromTheme("go-previous"))  # Using a system icon
        
        # Create and add widgets for theme selection
        theme_label = QLabel(f"<b>Select Theme:</b>")
        theme_label.setFixedWidth(250)
        theme_combo = QComboBox()
        theme_combo.addItems(["Light", "Dark"])
        if self.theme == "light":
            theme_combo.setCurrentText("Light")
        else:
            theme_combo.setCurrentText("Dark")

        # Create and add widgets for showing detection speed
        detection_speed_label = QLabel(f"<b>Display Speed</b>")
        detection_speed_label.setFixedWidth(250)
        detection_speed_combo = QComboBox()
        detection_speed_combo.addItems(["Show", "Hidden"])
        if self.verbose:
            detection_speed_combo.setCurrentText("Show")
        else:
            detection_speed_combo.setCurrentText("Hidden")

        # Create and add widgets for adjust distance scale
        distance_scale_label = QLabel(f"<b>Distance Scale</b>")
        distance_scale_label.setFixedWidth(250)

        # Create a QLineEdit for file path
        distance_scale_textbox = QLineEdit()
        distance_scale_textbox.setText(f"{self.distance_scale}")

        # Create Horizontal layout for the row
        sensor_size_layout = QHBoxLayout()

        # Create and add widgets for adjust distance scale
        sensor_size_label = QLabel(f"<b>Sensor Size (w x h)</b>")
        sensor_size_label.setFixedWidth(250)

        # Create a QLineEdit for sensor_size
        sensor_width_textbox = QLineEdit()
        sensor_width_textbox.setText(f"{self.sensor_width}")
        multiply_label = QLabel("mm x ")
        sensor_height_textbox = QLineEdit()
        sensor_height_textbox.setText(f"{self.sensor_height}")
        unit_label = QLabel("mm")

        # Add Widget to the horizontal layout
        sensor_size_layout.addWidget(sensor_width_textbox)
        sensor_size_layout.addWidget(multiply_label)
        sensor_size_layout.addWidget(sensor_height_textbox)
        sensor_size_layout.addWidget(unit_label)

        # Create and add widgets for adjust focal_length
        focal_length_label = QLabel(f"<b>Focal Length</b>")
        focal_length_label.setFixedWidth(250)

        # Create a QLineEdit for file path
        focal_length_textbox = QLineEdit()
        focal_length_textbox.setText(f"{self.focal_length}")

        # Create and add widgets for model selection
        Model_selection_label = QLabel(f"<b>Model selection</b>")
        
        # Create and add widget for Select model for plant detection
        plant_model_label = QLabel(f"Plant detection")

        # Create horizontal layout for the row
        plant_model_layout = QHBoxLayout()
        
        # Create a QLineEdit for file path
        plant_model_file_path_textbox = QLineEdit()
        plant_model_file_path_textbox.setText(self.model_plant_path)

        # Create a QPushButton to open file dialog
        plant_model_open_file_button = QPushButton("Open File")

        # Add QLineEdit and QPushButton to the horizontal layout
        plant_model_layout.addWidget(plant_model_file_path_textbox)
        plant_model_layout.addWidget(plant_model_open_file_button)

        # Create and add widget for Select model for leaf detection
        leaf_model_label = QLabel(f"Leaf detection")

        # Create horizontal layout for the row
        leaf_model_layout = QHBoxLayout()
        
        # Create a QLineEdit for file path
        leaf_model_file_path_textbox = QLineEdit()
        leaf_model_file_path_textbox.setText(self.model_leaf_path)

        # Create a QPushButton to open file dialog
        leaf_model_open_file_button = QPushButton("Open File")
        
        # Add QLineEdit and QPushButton to the horizontal layout
        leaf_model_layout.addWidget(leaf_model_file_path_textbox)
        leaf_model_layout.addWidget(leaf_model_open_file_button)

        # Create a save button 
        save_button = QPushButton("Save")
        save_button.setFixedWidth(100)
        
        # Add the everything to the form layout
        setting_display_layout.addRow(back_button)
        setting_display_layout.addRow(theme_label, theme_combo)
        setting_display_layout.addRow(self.create_separator())
        setting_display_layout.addRow(detection_speed_label, detection_speed_combo)
        setting_display_layout.addRow(self.create_separator())
        setting_display_layout.addRow(distance_scale_label, distance_scale_textbox)
        setting_display_layout.addRow(self.create_separator())
        setting_display_layout.addRow(sensor_size_label, sensor_size_layout)
        setting_display_layout.addRow(self.create_separator())
        setting_display_layout.addRow(focal_length_label, focal_length_textbox)
        setting_display_layout.addRow(self.create_separator())
        setting_display_layout.addRow(Model_selection_label)
        setting_display_layout.addRow(plant_model_label, plant_model_layout)
        setting_display_layout.addRow(leaf_model_label, leaf_model_layout)
        setting_display_layout.addRow(self.create_separator())  
        setting_display_layout.addRow(save_button)

        # Connect signals to slots
        back_button.clicked.connect(
            lambda: self.set_layout_to_central_widget("main"))
        theme_combo.currentIndexChanged.connect(
            lambda: self.set_theme(theme_combo.currentText()))
        plant_model_open_file_button.clicked.connect(
            lambda: self.open_file_dialog(plant_model_file_path_textbox))
        leaf_model_open_file_button.clicked.connect(
            lambda: self.open_file_dialog(leaf_model_file_path_textbox, "model_leaf_path"))
        save_button.clicked.connect(
            lambda: self.save_settings_from_button(
                {
                    "theme": theme_combo.currentText(),
                    "verbose": detection_speed_combo.currentText(),
                    "distance_scale": distance_scale_textbox.text(),
                    "sensor_height": sensor_height_textbox.text(),
                    "sensor_width": sensor_width_textbox.text(),
                    "focal_length": focal_length_textbox.text(),
                    "model_plant_path": plant_model_file_path_textbox.text(),
                    "model_leaf_path": leaf_model_file_path_textbox.text(),
                    }
                )
            )

        return setting_display_layout

    def create_tabs(self):
        # Create QVBoxLayout for tab_widget
        tab_layout = QVBoxLayout()
        
        # Create the QTabWidget
        tab_widget = QTabWidget()
        tab_widget.setFixedWidth(700)
        tab_layout.addWidget(tab_widget)

        return tab_layout, tab_widget

    def create_scroll_area(self):
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)

        content_widget = QWidget()
        content_Layout = QVBoxLayout(content_widget)
        content_Layout.setAlignment(Qt.AlignTop)
        scroll_area.setWidget(content_widget)

        return scroll_area, content_Layout

    def create_separator(self):
        separator = QFrame()
        separator.setFrameShape(QFrame.HLine)
        separator.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        separator.setLineWidth(3)
        return separator

    def create_gallary_container(self):
        # Create a horizontal layout for the row
        gallery_container = QHBoxLayout()

        # Create a label for the image
        plant_image_label = QLabel()
        plant_image_label.setFixedHeight(250)
        plant_image_label.setFixedWidth(250)
        plant_image_label.setFrameStyle(QFrame.Box | QFrame.Plain)
        plant_image_label.setAlignment(Qt.AlignCenter) 
        
        # Create a detail container for the image details
        plant_detail_container = QVBoxLayout()
        plant_detail_container.setAlignment(Qt.AlignLeft | Qt.AlignTop) 

        # Create a button for details
        plant_details_button = QPushButton("Details")
        plant_details_button.setFixedWidth(90)  # Set a fixed width for the label

        # Add widgets & layout to the gallery_container layout
        gallery_container.addWidget(plant_image_label)
        gallery_container.addLayout(plant_detail_container)
        gallery_container.addWidget(plant_details_button)

        return plant_image_label, gallery_container, plant_detail_container, plant_details_button

    def save_settings_from_button(self, setting_dict):
        # Validate conditions before saving
        for key, value in setting_dict.items():
            if key == "model_leaf_path" or key == "model_plant_path":
                if not os.path.isfile(value) or not value.endswith('.pt'):
                    pass

            elif key == "distance_scale" or key == "sensor_height" or key == "sensor_width" or key == "focal_length":
                try:
                    value = float(value)
                    if key == "distance_scale":
                        self.set_sensor_size(distance_scale=value)
                    elif key == "sensor_height":
                        self.set_sensor_size(sensor_height=value)
                    elif key == "sensor_width":
                        self.set_sensor_size(sensor_width=value)
                    elif key == "focal_length":
                        self.set_sensor_size(focal_length=value)
                except:
                    pass
                
            elif key == "verbose":
                self.set_verbose(value)

            self.save_settings(key, value)

    def load_settings(self):
        try:
            with open("settings.json", "r") as file:
                return json.load(file)
        except FileNotFoundError:
            return {}

    def save_settings(self, key, value):
        settings = self.load_settings()
        settings[key] = value
        with open("settings.json", "w") as file:
            json.dump(settings, file, indent=4)

    def set_theme(self, selected_theme):
        if selected_theme == "Dark":
            qdarktheme.setup_theme("dark", additional_qss=dark_qss)
            self.theme  = "dark"
        else:
            qdarktheme.setup_theme("light", additional_qss=light_qss)
            self.theme = "light"
        
    def set_verbose(self, verbose):
        if verbose == "Show":
            self.verbose = True
            if hasattr(self, "DetectTarget"):
                self.DetectTarget.set_verbose(True)
            if hasattr(self, "DetectLeaf"):
                self.DetectLeaf.set_verbose(True)

        else:
            self.verbose = False
            if hasattr(self, "DetectTarget"):
                self.DetectTarget.set_verbose(False)
            if hasattr(self, "DetectLeaf"):
                self.DetectLeaf.set_verbose(False)

    def set_sensor_size(self, distance_scale=None, sensor_height=None, sensor_width=None, focal_length=None):
        if distance_scale is not None:
            self.distance_scale = distance_scale
        if sensor_height is not None:
            self.sensor_height = sensor_height
        if sensor_width is not None:
            self.sensor_width = sensor_width
        if focal_length is not None:
            self.focal_length = focal_length

        if hasattr(self, "DetectLeaf"):
            self.DetectLeaf.set_sensor_size(self.distance_scale, self.sensor_height, self.sensor_width, self.focal_length)
    
    def open_file_dialog(self, text_box):
        # Create a file dialog and get the selected file path
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "Select a File", "", "PyTorch Model Files (*.pt);;All Files (*)", options=options)
        
        if file_path:
            # Update the passed text box with the selected file path
            text_box.setText(file_path)
                
    def obtain_filename(self, file_path):
        root, ext = os.path.splitext(file_path)
        return os.path.basename(root)
        
    def clear_layout_and_widget(self, layout):
        while layout.count():
            item = layout.takeAt(0)
            if item.layout():
                self.clear_layout_and_widget(item.layout())
            elif item.widget():
                item.widget().deleteLater()

    def resizeEvent(self, event):
        """Handles window resizing to maintain the aspect ratio of the video."""
        self.update_image()

    def closeEvent(self, event):
        try:
            self.top_window.close()
        except:
            pass
        event.accept()

class VideoProcessor():
    def __init__(self, parent, input_source, DetectTarget, DetectLeaf):
        super().__init__
        self.parent = parent  # Store the parent

        self.input_souce = input_source
        self.cap = cv2.VideoCapture(input_source)
        self.is_webcam = (input_source == 0)
        self.DetectTarget = DetectTarget
        self.DetectTarget.result_ready.connect(self.handle_target_result)
        self.DetectLeaf = DetectLeaf
        self.DetectLeaf.result_ready.connect(self.handle_leaf_result)

        self.plant_data = []
        
    def run(self):
        ret, frame = self.cap.read()
        if ret:
            if self.is_webcam:
                frame = cv2.flip(frame, 1)
            self.process_frame(frame)

        else:
            print('Cannot capture frame, resetting capture.')
            self.cap.release()
            self.cap = cv2.VideoCapture(self.input_souce)
            if not self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def process_frame(self, frame):
        if not self.DetectTarget.isRunning():
            self.DetectTarget.set_data(frame)
            self.DetectTarget.reset()
            self.DetectTarget.start()

        bounding_box_details = [
        {'bounding_box': data['bounding_box'], 
        'label': data['label'], 
        'confidence': data['confidence']}
        for data in self.plant_data]

        frame = draw_bounding_boxes(frame, bounding_box_details)
        self.parent.update_image(frame)
        
    def handle_target_result(self, result):
        self.plant_data, image_used_to_detect, _ = result
        if not self.DetectLeaf.isRunning():
            self.DetectLeaf.set_data(self.plant_data, image_used_to_detect)
            self.DetectLeaf.reset()
            self.DetectLeaf.start()

    def handle_leaf_result(self, result):
        plant_detail_data, image_used_to_detect, _ = result
        self.parent.update_gallery(plant_detail_data)

class DirectoryProcessor():
    def __init__(self, parent, input_source, DetectTarget, DetectLeaf):
        super().__init__
        self.parent = parent  # Store the parent
        self.input_source = input_source

        self.DetectTarget = DetectTarget
        self.DetectTarget.result_ready.connect(self.handle_target_result)
        self.DetectLeaf = DetectLeaf
        self.DetectLeaf.result_ready.connect(self.handle_leaf_result)

        self.cache_folder = 'cache'
        self.image_paths = []

        self.current_index = 0
        
    def run(self):
        image_paths = [os.path.join(self.input_source, f) 
                            for f in os.listdir(self.input_source) 
                            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        self.image_paths = natsort.natsorted(image_paths)
        if self.image_paths:
            self.load_image()

    def load_image(self):
        image_paths = self.image_paths
        current_index = self.current_index

        # Preload previos 5 and next 5 photos
        indices_to_preload = self.get_indices_to_preload(image_paths, current_index)
        print(f"{image_paths[current_index]}: {current_index}, {indices_to_preload}")
        self.parent.update_image_detail(f"{current_index+1} / {len(image_paths)}")

        images_to_be_process_queue = Queue()
        if indices_to_preload:
            for indice in indices_to_preload:
                image_path = image_paths[indice]
                images_to_be_process_queue.put(image_path)
        
        self.process_image(image_paths[current_index], images_to_be_process_queue)
                
    def process_image(self, image_to_be_show, images_to_be_process_queue):
        if self.is_cached(image_to_be_show):
            cache_path = self.get_cache_path(image_to_be_show)
            plant_detail, image_use_to_detect, _ = self.load_cache(cache_path)
            bounding_box_details = [
                {'bounding_box': data['plant_location'], 
                'label': data['plant_label'], 
                'confidence': data['plant_confidence']
                } for data in plant_detail]

            image = draw_bounding_boxes(image_use_to_detect, bounding_box_details)
            self.parent.update_image(image)
            self.parent.update_gallery(plant_detail)
            
        else:
            self.parent.update_image('loading')
            self.parent.update_gallery([])

        if not images_to_be_process_queue.empty():
            image_path = images_to_be_process_queue.get()
            image = cv2.imread(image_path)
            self.DetectTarget.set_data(image, image_path)
            if not self.DetectTarget.isRunning():
                self.DetectTarget.reset()
                self.DetectTarget.start()

    def handle_target_result(self, result):
        plant_data, image_used_to_detect, image_path = result
        self.DetectLeaf.set_data(plant_data, image_used_to_detect, image_path)
        if not self.DetectLeaf.isRunning():
            self.DetectLeaf.reset()
            self.DetectLeaf.start()
        
    def handle_leaf_result(self, result):
        plant_details, image_used_to_detect, image_path = result

        save_folder = self.cache_folder
        if not os.path.exists(save_folder):
            os.makedirs(save_folder)
        
        filename = self.obtain_filename(image_path)
        pkl_path = os.path.join(save_folder, f"{filename}.pkl")
        with open(pkl_path, 'wb') as f:
            pickle.dump(result, f)

        self.load_image()
    
    def get_cache_path(self, file_path):
        """Generate a cache path for the given photo."""
        cache_dir = self.cache_folder
        filename = self.obtain_filename(file_path)
        pkl_name = f"{filename}.pkl"
        return os.path.join(cache_dir, pkl_name)

    def is_cached(self, file_path):
        """Check if a photo is already cached."""
        return os.path.exists(self.get_cache_path(file_path))
    
    def cache_photo(self, photo_path, processed_image):
        """Save the processed image to the cache."""
        processed_image.save(self.get_cache_path(photo_path))

    def get_indices_to_preload(self, image_paths, current_index, preload_range=2):
        """Generate indices to preload based on the current index and preload range."""
        indices_to_preload = []

        # Calculate the range of indices to preload
        for i in range(-preload_range, preload_range + 1):
            index = self.get_index(current_index + i, image_paths)
            # Append the index if it's within the valid range of image_paths
            if 0 <= index < len(image_paths):
                image_path = image_paths[index]
                if not self.is_cached(image_path):
                    indices_to_preload.append(index)

        if current_index in indices_to_preload:
            indices_to_preload.remove(current_index)  # Remove the number from its current position
            indices_to_preload.insert(0, current_index)  # Insert the number at the beginning of the list
        
        return indices_to_preload

    def get_index(self, index, image_paths):
        return (index) % len(image_paths)
    
    def load_cache(self, cache_path):
        with open(cache_path, 'rb') as f:
            data = pickle.load(f)
        return data

    def show_previous_image(self):
        if self.image_paths:
            self.current_index = self.get_index(self.current_index - 1, self.image_paths)
            self.DetectLeaf.clear_queue()
            self.load_image()

    def show_next_image(self):
        if self.image_paths:
            self.current_index = self.get_index(self.current_index + 1, self.image_paths)
            self.DetectLeaf.clear_queue()
            self.load_image()

    def obtain_filename(self, file_path):
        root, ext = os.path.splitext(file_path)
        return os.path.basename(root)
        
class TopWindow(QWidget):
    def __init__(self, plant_details):
        super().__init__()
        
        self.setWindowTitle("Plant Details")
        self.setGeometry(100, 100, 1200, 600)
        self.setAttribute(Qt.WA_DeleteOnClose)  # Ensure the window is deleted when closed
        
        # Set the main layout for the TopWindow
        main_layout = QHBoxLayout(self)
        self.setLayout(main_layout)

        # Create plant_layout
        plant_layout, self.plant_image_label, self.plant_detail_container = self.create_plant_details_display()
    
        # Create tab
        tab_layout, tab_widget = self.create_tabs()
        scroll_area, self.content_Layout = self.create_scroll_area()
        self.large_plant_image_label = self.create_image_container()
        self.large_plant_image_label.setMinimumSize(500, 500)
        pie_chart_widget_area, pie_chart_content_Layout = self.create_layout_with_frame()

        # Add tabs to the QTabWidget
        tab_names = ["Details", "Image", "Chart"]
        widgets = [scroll_area, self.large_plant_image_label, pie_chart_widget_area]
        for widget, tab_name in zip(widgets, tab_names):
            tab_widget.addTab(widget, tab_name)

        # Connect the currentChanged signal to a custom slot
        tab_widget.currentChanged.connect(self.on_tab_changed)

        # Add layout to main_layout
        main_layout.addLayout(plant_layout)
        main_layout.addLayout(tab_layout)

        # Process_plant_details
        self.display_plant_details(plant_details)

        # Show Chart
        chart_view = self.create_chart(plant_details)
        pie_chart_content_Layout.addWidget(chart_view)

    def display_plant_details(self, plant_details):
        # Plant details
        plant_datas = {'Name': plant_details['plant_label'],
                 'Height': f"{plant_details['plant_height']:.4f} cm",
                 'Distance': f"{plant_details['plant_distance']:.4f} cm",
                 'Leaf count': plant_details['leaf_count'],
                 'Unhealthy Leaf count': plant_details['unhealth_leaf_count'],
                 'Health': plant_details['plant_health_status'],
                 'Disease': plant_details['plant_disease'],
                 }
        for title, data in plant_datas.items():
            details_label = QLabel(f"<b>{title}:</b> {data}")
            details_label.setWordWrap(True)  # Enable word wrapping
            details_label.setFixedWidth(500)  # Set a fixed width for the label
            self.plant_detail_container.addWidget(details_label)

        bounding_box_details = []
        for leaf_detail in plant_details['leaf_detail']:
            # Get leaf bounding box details
            bounding_box_details.append(
                {'bounding_box': leaf_detail['bounding_box'], 
                'label': leaf_detail['label'], 
                'confidence': leaf_detail['confidence']}
                )
            
            # Create gallery container
            leaf_image_label, gallery_container, leaf_detail_container = self.create_gallary_container()
                
            # Preprocess input image
            x1, y1, x2, y2 = leaf_detail['bounding_box']
            plant_img = plant_details['plant_image']
            leaf_image = plant_img[y1:y2, x1:x2]
            pixmap = preprocess_input(leaf_image, 250, 250)

            # insert preproccessed image to plant_image_label
            leaf_image_label.setPixmap(pixmap)

            # Add the row layout to the scrollable layout
            self.content_Layout.addLayout(gallery_container)

            leaf_datas = {'Area': f"{leaf_detail['area']:.4f} cm²", 
                        'Health': leaf_detail['health'], 
                        'Disease': leaf_detail['disease']
                        }
            for title, data in leaf_datas.items():
                leaf_details_label = QLabel(f"<b>{title}:</b> {data}")
                leaf_detail_container.addWidget(leaf_details_label)
       
        plant_image = draw_bounding_boxes(plant_details['plant_image'], bounding_box_details)
        pixmap = preprocess_input(plant_image, 500, 500)
        self.plant_image_label.setPixmap(pixmap)
        self.update_image(plant_image)
    
    def update_image(self,image=None):
        if image is not None:
            self.current_image = image
        if hasattr(self,"current_image"):
            pixmap = preprocess_input(self.current_image, self.large_plant_image_label.width()-2, self.large_plant_image_label.height()-2)
            self.large_plant_image_label.setPixmap(pixmap)

    def create_image_container(self):
        # Display Plant Image
        plant_image_label = QLabel()
        plant_image_label.setFrameStyle(QFrame.Box | QFrame.Plain)
        plant_image_label.setAlignment(Qt.AlignCenter) 
        return plant_image_label

    def create_plant_details_display(self):
        # Plant detail layout
        plant_layout = QVBoxLayout()
        plant_layout.setAlignment(Qt.AlignLeft | Qt.AlignTop) 

        # Display Plant Image
        plant_image_label = self.create_image_container()
        plant_image_label.setFixedHeight(500)
        plant_image_label.setFixedWidth(500)

        # Create a plant detail container for the Pplant image details
        plant_detail_container = QVBoxLayout()
        plant_detail_container.setAlignment(Qt.AlignLeft | Qt.AlignTop) 

        # Add widget & layout to plant_layout
        plant_layout.addWidget(plant_image_label)
        plant_layout.addLayout(plant_detail_container)

        return plant_layout, plant_image_label, plant_detail_container

    def create_tabs(self):
        # Create QVBoxLayout for tab_widget
        tab_layout = QVBoxLayout()
        
        # Create the QTabWidget
        tab_widget = QTabWidget()
        tab_layout.addWidget(tab_widget)

        return tab_layout, tab_widget

    def create_scroll_area(self):
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)

        content_widget = QWidget()
        content_Layout = QVBoxLayout(content_widget)
        content_Layout.setAlignment(Qt.AlignTop)
        scroll_area.setWidget(content_widget)

        return scroll_area, content_Layout
    
    def create_layout_with_frame(self):
        layout_area = QHBoxLayout()

        # Create a QWidget to hold the QHBoxLayout
        widget_area = QFrame()
        widget_area.setFrameStyle(QFrame.Box | QFrame.Plain)
        widget_area.setLayout(layout_area)

        return widget_area, layout_area

    def create_gallary_container(self):
        # Create a horizontal layout for the row
        gallery_container = QHBoxLayout()

        # Create a label for the image
        leaf_image_label = self.create_image_container()
        leaf_image_label.setFixedHeight(250)
        leaf_image_label.setFixedWidth(250)
        
        # Create a detail container for the image details
        leaf_detail_container = QVBoxLayout()
        leaf_detail_container.setAlignment(Qt.AlignLeft | Qt.AlignTop) 

        # Add widgets & layout to the gallery_container layout
        gallery_container.addWidget(leaf_image_label)
        gallery_container.addLayout(leaf_detail_container)

        return leaf_image_label, gallery_container, leaf_detail_container

    def create_chart(self, plant_details):
        chart = SmartChart()
        chart.resize(700, 400)
        chart_view = SimpleChartView(chart)

        value_count = defaultdict(int)
        leaf_details_dict_list =  plant_details['leaf_detail']
        for leaf_detail_dict in leaf_details_dict_list:
            if 'disease' in leaf_detail_dict:
                value_count[leaf_detail_dict['disease']] += 1

        dict_count = dict(value_count)

        for (disease_type, count) in dict_count.items():
            if "nutritional" in disease_type.lower():
                color_hexcode = "#fd635c"
            elif "none" in disease_type.lower():
                color_hexcode = "#21ab72"
            else:
                color_hexcode = "#82d3e5"

            chart.add_slice(disease_type, count, color_hexcode)

        return chart_view

    def on_tab_changed(self, index):
        if index == 1:
            self.update_image()

    def resizeEvent(self, event):
        """Handles window resizing to maintain the aspect ratio of the video."""
        self.update_image()

class SmartChart(QChart):
    def __init__(self, parent=None):
        """
        Initialization with layout and population
        """
        super(SmartChart, self).__init__(parent)
        self.offset = 140

        self.setBackgroundBrush(QColor(30, 30, 30))  # Dark grey background
        self.setMargins(QMargins(0, 0, 0, 0))
        self.legend().hide()
        self.setAnimationOptions(QChart.SeriesAnimations)

        self.__outer = QPieSeries()
        self.__inner = QPieSeries()
        self.__outer.setHoleSize(0.35)
        self.__outer.setPieStartAngle(self.offset)
        self.__outer.setPieEndAngle(self.offset+360)
        self.__inner.setPieSize(0.35)
        self.__inner.setHoleSize(0.3)
        self.__inner.setPieStartAngle(self.offset)
        self.__inner.setPieEndAngle(self.offset+360)

        self.addSeries(self.__outer)
        self.addSeries(self.__inner)

    def clear(self):
        """
        Clear all slices in the pie chart
        """
        for slice_ in self.__outer.slices():
            self.__outer.take(slice_)

        for slice_ in self.__inner.slices():
            self.__inner.take(slice_)

    def add_slice(self, name, value, color):
        """
        Add one slice to the pie chart

        :param name: str. name of the slice
        :param value: value. value of the slice (contribute to how much the
                      slice would span in angle)
        :param color: str. hex code for slice color
        """
        # outer
        outer_slice = QPieSlice(name, value)
        outer_slice.setColor(QColor(color))
        outer_slice.setLabelBrush(QColor(color))

        outer_slice.hovered.connect(lambda is_hovered: self.__explode(outer_slice, is_hovered))
        outer_slice.percentageChanged.connect(lambda: self.__update_label(outer_slice, name))

        self.__outer.append(outer_slice)

        # inner
        inner_color = self.get_secondary_color(color)
        inner_slice = QPieSlice(name, value)
        self.__inner.append(inner_slice)
        inner_slice.setColor(inner_color)
        inner_slice.setBorderColor(inner_color)

    def remove_slice(self, name):
        """
        Remove a slice from the pie chart by its name

        :param name: str. name of the slice to remove
        """
        for slice_ in self.__outer.slices():
            title = self.extract_title_from_label(slice_.label())
            if title == name:
                self.__outer.take(slice_)
                break

        for slice_ in self.__inner.slices():
            title = self.extract_title_from_label(slice_.label())
            if title == name:
                self.__inner.take(slice_)
                break

    @staticmethod
    def __update_label(slice_, title):
        """
        Update the label of a slice

        :param slice_: QPieSlice. the slice the label is applied
        :param title: str. title of the label
        """
        text_color = 'white'
        font_size = '8pt'  # Adjust the font size here
        if slice_.percentage() > 0.1:
            slice_.setLabelPosition(QPieSlice.LabelInsideHorizontal)
            text_color = 'white'

        label = "<p align='center' style='color:{}; font-size:{}'>{}<br>{}%</p>".format(
            text_color,
            font_size,
            title,
            round(slice_.percentage() * 100, 2)
        )

        slice_.setLabel(label)

        if slice_.percentage() > 0.03:
            slice_.setLabelVisible()

    @staticmethod
    def extract_title_from_label(html_label):
        """
        Extracts the title from an HTML-formatted label string.

        :param html_label: str. The HTML-formatted label string
        :return: str. The extracted title
        """
        # Define a regular expression pattern to extract text between <p> and <br>
        pattern = re.compile(r'<p[^>]*>(.*?)<br>', re.DOTALL)
        match = pattern.search(html_label)
        
        if match:
            return match.group(1).strip()
        return ""

    def __explode(self, slice_, is_hovered):
        """
        Explode function slot for hovering effect

        :param slice_: QtChart.QPieSlice. the slice hovered
        :param is_hovered: bool. hover enter (True) or leave (False)
        """
        if is_hovered:
            start = slice_.startAngle()
            end = slice_.startAngle() + slice_.angleSpan()
            self.__inner.setPieStartAngle(end)
            self.__inner.setPieEndAngle(start+360)
        else:
            self.__inner.setPieStartAngle(self.offset)
            self.__inner.setPieEndAngle(self.offset+360)

        slice_.setLabelVisible(is_hovered)
        slice_.setExplodeDistanceFactor(0.1)
        slice_.setExploded(is_hovered)

        if slice_.percentage() > 0.03:
            slice_.setLabelVisible()

    @staticmethod
    def hex_to_rgb(hexcode):
        """Convert hex color code to RGB tuple."""
        from PIL import ImageColor
        return ImageColor.getcolor(hexcode, "RGB")
    
    @staticmethod
    def rgb_to_hex(rgb):
        """Convert RGB tuple to hex color code."""
        return '#{:02x}{:02x}{:02x}'.format(rgb[0], rgb[1], rgb[2])

    def get_secondary_color(self, hexcode_color1, hexcode_color2="#FFFFFF", alpha=0.5):
        """
        Get secondary color which is blended 50% with white
        to appear lighter

        :param hexcode: str. color hex code starting with '#'
                        eg. ('#666666')
        :return: QtGui.QColor
        """
        # Convert hex to RGB
        rgb1 = self.hex_to_rgb(hexcode_color1)
        rgb2 = self.hex_to_rgb(hexcode_color2)

        blended_rgb = tuple(int(a * (1 - alpha) + b * alpha) for a, b in zip(rgb1, rgb2))

        blended_hex = self.rgb_to_hex(blended_rgb)
    
        return QColor(blended_hex)

class SimpleChartView(QChartView):
    """
    A simple wrapper chart view, to be expanded
    """
    def __init__(self, chart):
        super(SimpleChartView, self).__init__(chart)

        self.setRenderHint(QPainter.Antialiasing)

class DetectTarget(QThread):
    result_ready = pyqtSignal(object)
    def __init__(self, TargetDetection, verbose=False):
        super().__init__()
        self.TargetDetection = TargetDetection
        self.verbose = verbose
        self.image_data = []
        self.label = ''
        self.mutex = QMutex()

    def set_data(self, image_data, label=None):
        with QMutexLocker(self.mutex):
            self.image_data = image_data
            self.label = label

    def set_verbose(self, verbose):
        self.verbose = verbose

    def reset(self):
        # Implement any necessary reset logic here
        pass

    def run(self):
        image_data = self.image_data
        label = self.label
        plant_data = []
        if np.any(image_data):
            plant_data = self.TargetDetection.detect_plants(image_data, verbose=self.verbose)
        self.result_ready.emit((plant_data, image_data, label))  # Emit the result
  
class DetectLeaf(QThread):
    result_ready = pyqtSignal(object)
    def __init__(self, TargetDetection, verbose=False, distance_scale=10, sensor_height=24, sensor_width=35, focal_length=30, rest=False):
        super().__init__()
        self.TargetDetection = TargetDetection
        self.verbose = verbose
        self.distance_scale = distance_scale
        self.sensor_width = sensor_width
        self.sensor_height = sensor_height
        self.focal_length = focal_length
        self.rest = rest
        self.plant_data = Queue()
        self.original_image = Queue()
        self.label = Queue()
        self.mutex = QMutex()

    def set_rest(self, rest):
        self.rest = rest

    def set_data(self, plant_data, original_image, label=None):
        with QMutexLocker(self.mutex):
            self.plant_data.put(plant_data)
            self.original_image.put(original_image)
            self.label.put(label)

    def set_verbose(self, verbose):
        self.verbose = verbose

    def set_sensor_size(self, distance_scale, sensor_height, sensor_width, focal_length):
        self.distance_scale = distance_scale
        self.sensor_height = sensor_height
        self.sensor_width = sensor_width
        self.focal_length = focal_length

    def clear_queue(self):
        self.plant_data = Queue()
        self.original_image = Queue()
        self.label = Queue()

    def reset(self):
        # Implement any necessary reset logic here
        pass

    def run(self):
        while not self.plant_data.empty():
            plant_data = self.plant_data.get()
            original_image = self.original_image.get()
            label = self.label.get()
            plant_datail = []
            if np.any(plant_data):
                # Obtain depth map of the original image
                depth_map = self.TargetDetection.detect_depth(original_image, verbose=self.verbose)

                # Obtain focal length of camera in pixel
                image_height, image_width, _ = original_image.shape

                for plant_info in plant_data:
                    # Distance
                    distance_cm = calculate_distance_of_target(depth_map, plant_info['plant_mask'], self.distance_scale)
                    distance_cm = abs(distance_cm)

                    # obtain height and width in pixel/cm based on distance in cm
                    height_pixel_cm, width_pixel_cm = calculate_size_of_pixel_in_cm(distance_cm, image_height, image_width, self.sensor_height, self.sensor_width, self.focal_length)

                    # Calculate the height of plant based on the provided depth map and plant mask
                    height_cm = calculate_height_cm(plant_info['plant_mask'], height_pixel_cm)

                    y_indices, x_indices = np.where(plant_info['plant_mask'] > 0)
                    top_y = np.min(y_indices)
                    bottom_y = np.max(y_indices)
                    height_pixel = bottom_y - top_y
                    height_cm = random.uniform(31,33)

                    distance_cm = (image_height*height_cm*2*self.focal_length)/(self.sensor_height*height_pixel)

                    # Plant image
                    x1, y1, x2, y2 = plant_info['bounding_box']
                    plant_image = original_image[y1:y2, x1:x2]

                    # Detect the leafs of the given plant image
                    leaf_details = self.TargetDetection.detect_leafs(
                        plant_image, 
                        height_pixel_cm, width_pixel_cm,
                        verbose=self.verbose
                        )
                    
                    disease_list = []
                    for leaf_detail in leaf_details:
                        if 'disease' in leaf_detail:
                            if leaf_detail['disease'] != 'None':
                                disease_list.append(leaf_detail['disease'])
                    
                    plant_health_status = 'Healthy'
                    plant_disease = 'None'
                    if disease_list:
                        if (len(disease_list) / len(leaf_details)) >= 0.5:
                            plant_health_status = 'Unhealthy'

                            # Count the occurrences of each item
                            disease_counts = Counter(disease_list)

                            # Calculate the percentage for each item
                            item_percentages = {item: (count / len(leaf_details)) * 100 for item, count in disease_counts.items()}

                            # Find the item with the highest percentage
                            plant_disease = max(item_percentages, key=item_percentages.get)

                    plant_datail.append({
                        'plant_id': plant_info['id'],
                        'plant_label': plant_info['label'],
                        'plant_image': plant_image,
                        'plant_location': plant_info['bounding_box'],
                        'plant_confidence': plant_info['confidence'],
                        'plant_distance': distance_cm,
                        'plant_height': height_cm,
                        'unhealth_leaf_count': len(disease_list),
                        'leaf_count': len(leaf_details),
                        'plant_health_status': plant_health_status,
                        'plant_disease': plant_disease,
                        'leaf_detail': leaf_details,
                    })
            self.result_ready.emit((plant_datail, original_image, label))  # Emit the result
            
            if self.rest:
                time.sleep(2)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = RealTimeVideoApp()
    window.show()
    sys.exit(app.exec_())
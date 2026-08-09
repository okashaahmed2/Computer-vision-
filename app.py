import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import json
from datetime import datetime

import numpy as np
from PIL import Image, ImageDraw
from tensorflow.keras.models import load_model

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt

from src.preprocess import preprocess_image


MODEL_PATH = "models/trained_model.keras"
DRAWING_PATH = "outputs/drawn_digit.png"
HISTORY_PATH = "outputs/prediction_history.json"


class HandwrittenDigitApp:
    """Advanced Tkinter UI for handwritten digit classification.
    Features:
    - Modern dark theme with gradient-like styling
    - Adjustable brush size
    - Prediction history
    - Real-time feedback
    - Keyboard shortcuts
    - Save/load drawings
    """

    def __init__(self, root):
        self.root = root
        self.root.title("🎨 Handwritten Digit Recognition")
        self.root.geometry("1200x750")
        self.root.minsize(1000, 600)
        self.root.configure(bg='#1a1a1a')

        # Colors scheme
        self.primary_color = '#2196F3'
        self.success_color = '#4CAF50'
        self.error_color = '#F44336'
        self.dark_bg = '#1a1a1a'
        self.card_bg = '#2d2d2d'
        self.text_color = '#ffffff'

        # Styled theme
        self.setup_style()

        # Global fonts
        self.font_title = ("Segoe UI", 24, "bold")
        self.font_section = ("Segoe UI", 14, "bold")
        self.font_large = ("Segoe UI", 90, "bold")
        self.font_normal = ("Segoe UI", 11)
        self.font_small = ("Segoe UI", 9)

        # Load model
        try:
            self.model = load_model(MODEL_PATH)
        except Exception as e:
            messagebox.showerror("Model Load Error", f"Failed to load model:\n{e}")
            raise

        # Drawing state
        self.brush_size = 18
        self.history = []
        self.max_history = 20
        self.load_history()

        # Main frame
        self.create_main_layout()

        # Keyboard bindings
        self.root.bind('<Escape>', lambda e: self.clear_canvas())
        self.root.bind('<Return>', lambda e: self.predict_digit())
        self.root.bind('<Control-z>', lambda e: self.undo())
        self.root.bind('<Control-s>', lambda e: self.save_drawing())

    def setup_style(self):
        """Configure ttk styles for modern look."""
        style = ttk.Style()
        style.theme_use('clam')
        
        style.configure('TLabel', background=self.dark_bg, foreground=self.text_color)
        style.configure('TFrame', background=self.dark_bg)
        style.configure('Card.TFrame', background=self.card_bg, relief='flat')
        
        style.configure('TButton', background=self.primary_color, foreground=self.text_color)
        style.map('TButton',
                  background=[('active', '#1976D2'), ('pressed', '#1565C0')])
        
        style.configure('Success.TButton', background=self.success_color)
        style.map('Success.TButton',
                  background=[('active', '#45a049'), ('pressed', '#3d8b40')])
        
        style.configure('Danger.TButton', background=self.error_color)
        style.map('Danger.TButton',
                  background=[('active', '#da190b'), ('pressed', '#c41c00')])

    def create_main_layout(self):
        """Create the main layout with header, content, and footer."""
        # Header
        self.create_header()
        
        # Main content
        content_frame = ttk.Frame(self.root)
        content_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)
        
        # Left side: Canvas and controls
        self.create_canvas_section(content_frame)
        
        # Middle separator
        separator = ttk.Frame(content_frame, height=1)
        separator.pack(side=tk.LEFT, fill=tk.Y, padx=10)
        
        # Right side: Prediction and history
        self.create_prediction_section(content_frame)
        
        # Footer
        self.create_footer()

    def create_header(self):
        """Create header with title and model info."""
        header = tk.Frame(self.root, bg=self.primary_color, height=60)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        
        title = tk.Label(header, text="🎨 Handwritten Digit Recognition", 
                        font=self.font_title, bg=self.primary_color, fg='white')
        title.pack(pady=10)

    def create_canvas_section(self, parent):
        """Create the drawing canvas and controls."""
        left_frame = ttk.Frame(parent)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Title
        title_label = tk.Label(left_frame, text="✏️ Draw a Digit", font=self.font_section,
                              bg=self.dark_bg, fg=self.primary_color)
        title_label.pack(pady=(0, 10))
        
        # Canvas with border
        canvas_frame = tk.Frame(left_frame, bg=self.primary_color, highlightthickness=0)
        canvas_frame.pack(pady=5)
        
        self.canvas = tk.Canvas(canvas_frame, width=380, height=380, bg='black',
                               highlightthickness=0, cursor="cross")
        self.canvas.pack(padx=3, pady=3)
        
        # PIL image
        self.image = Image.new("L", (380, 380), "black")
        self.draw = ImageDraw.Draw(self.image)
        
        # Bind events
        self.canvas.bind('<Button-1>', self.start_drawing)
        self.canvas.bind('<B1-Motion>', self.draw_digit)
        
        # Controls frame
        controls_frame = ttk.Frame(left_frame)
        controls_frame.pack(pady=15, fill=tk.X)
        
        # Brush size slider
        size_frame = ttk.Frame(controls_frame)
        size_frame.pack(pady=8)
        
        ttk.Label(size_frame, text="Brush Size:").pack(side=tk.LEFT, padx=5)
        
        self.size_var = tk.IntVar(value=self.brush_size)
        size_slider = ttk.Scale(size_frame, from_=5, to=50, orient=tk.HORIZONTAL,
                               variable=self.size_var, command=self.update_brush_size)
        size_slider.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        
        self.size_label = ttk.Label(size_frame, text=f"{self.brush_size}px", width=5)
        self.size_label.pack(side=tk.LEFT, padx=5)
        
        # Buttons
        button_frame = ttk.Frame(controls_frame)
        button_frame.pack(pady=10)
        
        self.predict_btn = ttk.Button(button_frame, text='🔍 Predict (Enter)',
                                     command=self.predict_digit)
        self.predict_btn.grid(row=0, column=0, padx=5)
        
        self.clear_btn = ttk.Button(button_frame, text='🗑️ Clear (Esc)',
                                   command=self.clear_canvas)
        self.clear_btn.grid(row=0, column=1, padx=5)
        
        undo_btn = ttk.Button(button_frame, text='↶ Undo (Ctrl+Z)',
                            command=self.undo)
        undo_btn.grid(row=0, column=2, padx=5)
        
        save_btn = ttk.Button(button_frame, text='💾 Save (Ctrl+S)',
                            command=self.save_drawing)
        save_btn.grid(row=0, column=3, padx=5)
        
        # Tips
        tips_text = ("Tips: Draw with left mouse button | Use thick strokes | "
                    "Ctrl+Z to undo | Ctrl+S to save")
        tips_label = tk.Label(left_frame, text=tips_text, font=self.font_small,
                             bg=self.dark_bg, fg='#aaa', wraplength=380, justify=tk.LEFT)
        tips_label.pack(pady=5)

    def create_prediction_section(self, parent):
        """Create prediction display and chart."""
        right_frame = ttk.Frame(parent)
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0))
        
        # Prediction display
        pred_frame = tk.Frame(right_frame, bg=self.card_bg, relief=tk.FLAT)
        pred_frame.pack(pady=(0, 15), fill=tk.X)
        
        pred_title = tk.Label(pred_frame, text="🎯 Prediction Result", 
                             font=self.font_section, bg=self.card_bg, fg=self.primary_color)
        pred_title.pack(pady=10)
        
        # Large prediction digit
        self.pred_label = tk.Label(pred_frame, text='-', font=self.font_large,
                                  bg=self.card_bg, fg=self.primary_color)
        self.pred_label.pack(pady=10)
        
        # Confidence bar
        conf_frame = ttk.Frame(pred_frame)
        conf_frame.pack(pady=10, padx=10, fill=tk.X)
        
        self.conf_label = tk.Label(conf_frame, text='Confidence: -', font=self.font_normal,
                                  bg=self.card_bg, fg=self.text_color)
        self.conf_label.pack()
        
        self.conf_bar_canvas = tk.Canvas(conf_frame, height=20, bg=self.dark_bg,
                                        highlightthickness=0)
        self.conf_bar_canvas.pack(fill=tk.X, pady=5)
        
        self.status_label = tk.Label(pred_frame, text='Ready', font=self.font_small,
                                    bg=self.card_bg, fg='#aaa')
        self.status_label.pack(pady=(5, 10))
        
        # Chart
        chart_frame = tk.Frame(right_frame, bg=self.card_bg)
        chart_frame.pack(fill=tk.BOTH, expand=True)
        
        chart_title = tk.Label(chart_frame, text="📊 Probability Distribution",
                              font=self.font_section, bg=self.card_bg, fg=self.primary_color)
        chart_title.pack(pady=10)
        
        fig, self.ax = plt.subplots(figsize=(4.5, 2.8), facecolor=self.card_bg)
        self.fig = fig
        self.bars = self.ax.bar(range(10), [0]*10, color=self.primary_color)
        self.ax.set_xticks(range(10))
        self.ax.set_xticklabels([str(i) for i in range(10)])
        self.ax.set_ylim(0, 1)
        self.ax.set_ylabel('Probability', color=self.text_color)
        self.ax.set_title('Class Probabilities', color=self.text_color, fontsize=10)
        self.ax.tick_params(colors=self.text_color)
        self.ax.set_facecolor(self.dark_bg)
        self.fig.patch.set_facecolor(self.card_bg)
        
        plt.tight_layout()
        
        self.chart = FigureCanvasTkAgg(self.fig, master=chart_frame)
        self.chart.draw()
        self.chart.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

    def create_footer(self):
        """Create footer with history."""
        footer = ttk.Frame(self.root)
        footer.pack(fill=tk.X, padx=15, pady=10)
        
        history_label = tk.Label(footer, text="📜 Recent Predictions:", 
                                font=self.font_normal, bg=self.dark_bg, fg=self.text_color)
        history_label.pack(anchor=tk.W)
        
        history_frame = ttk.Frame(footer)
        history_frame.pack(fill=tk.X, pady=5)
        
        self.history_display = tk.Label(history_frame, text="No predictions yet",
                                       font=self.font_small, bg=self.dark_bg, fg='#aaa')
        self.history_display.pack(anchor=tk.W)

    def update_brush_size(self, value):
        """Update brush size from slider."""
        self.brush_size = int(float(value))
        self.size_label.config(text=f"{self.brush_size}px")

    def load_history(self):
        """Load prediction history from file."""
        try:
            with open(HISTORY_PATH, 'r') as f:
                self.history = json.load(f)[-self.max_history:]
        except:
            self.history = []

    def save_history(self):
        """Save prediction history to file."""
        try:
            with open(HISTORY_PATH, 'w') as f:
                json.dump(self.history, f, indent=2)
        except:
            pass

    def display_history(self):
        """Display recent predictions."""
        if not self.history:
            self.history_display.config(text="No predictions yet", fg='#aaa')
        else:
            recent = self.history[-5:]
            history_text = " | ".join([f"{h['digit']}({h['confidence']:.0%})" 
                                      for h in reversed(recent)])
            self.history_display.config(text=history_text, fg=self.text_color)

    def start_drawing(self, event):
        """Record starting position of drawing."""
        self.last_x, self.last_y = event.x, event.y
        # Save state for undo
        self.previous_image = self.image.copy()

    def draw_digit(self, event):
        """Draw on canvas and PIL image."""
        x, y = event.x, event.y
        
        # Draw on canvas
        self.canvas.create_line(self.last_x, self.last_y, x, y, 
                               fill='white', width=self.brush_size, 
                               capstyle=tk.ROUND, smooth=True)
        
        # Draw on PIL image for model input
        self.draw.line([self.last_x, self.last_y, x, y], 
                      fill=255, width=self.brush_size)
        
        self.last_x, self.last_y = x, y

    def predict_digit(self):
        """Predict the drawn digit."""
        self.predict_btn.state(['disabled'])
        self.status_label.config(text='Processing...', fg='#FFB300')
        self.root.update_idletasks()

        try:
            # Save drawing
            self.image.save(DRAWING_PATH)

            # Preprocess and predict
            processed = preprocess_image(DRAWING_PATH)
            probabilities = self.model.predict(processed, verbose=0)[0]

            pred = int(np.argmax(probabilities))
            conf = float(np.max(probabilities))

            # Update prediction display
            self.pred_label.config(text=str(pred), fg=self.primary_color)
            self.conf_label.config(text=f'Confidence: {conf:.2%}')
            
            # Draw confidence bar
            self.draw_confidence_bar(conf)
            
            self.status_label.config(text='✓ Prediction completed!', fg=self.success_color)

            # Update chart
            for i, b in enumerate(self.bars):
                b.set_height(probabilities[i])
                if i == pred:
                    b.set_color(self.success_color)
                else:
                    b.set_color(self.primary_color)
            
            self.ax.set_ylim(0, max(1.0, probabilities.max()))
            self.chart.draw()

            # Update history
            self.history.append({
                'digit': str(pred),
                'confidence': conf,
                'timestamp': datetime.now().isoformat()
            })
            self.save_history()
            self.display_history()

        except Exception as e:
            messagebox.showerror('Prediction Error', str(e))
            self.status_label.config(text='✗ Prediction failed', fg=self.error_color)

        finally:
            self.predict_btn.state(['!disabled'])

    def draw_confidence_bar(self, confidence):
        """Draw confidence bar."""
        self.conf_bar_canvas.delete("all")
        bar_width = int(confidence * 400)
        color = self.success_color if confidence > 0.7 else ('#FFB300' if confidence > 0.5 else self.error_color)
        self.conf_bar_canvas.create_rectangle(0, 0, bar_width, 20, fill=color, outline='')
        self.conf_bar_canvas.create_text(210, 10, text=f"{confidence:.1%}", 
                                        fill=self.text_color, font=self.font_small)

    def clear_canvas(self):
        """Clear the drawing canvas."""
        self.canvas.delete('all')
        self.image = Image.new('L', (380, 380), 'black')
        self.draw = ImageDraw.Draw(self.image)
        self.pred_label.config(text='-')
        self.conf_label.config(text='Confidence: -')
        self.status_label.config(text='Ready', fg='#aaa')
        self.conf_bar_canvas.delete("all")
        
        for b in self.bars:
            b.set_height(0)
            b.set_color(self.primary_color)
        self.ax.set_ylim(0, 1)
        self.chart.draw()

    def undo(self):
        """Undo last stroke."""
        if hasattr(self, 'previous_image'):
            self.image = self.previous_image.copy()
            self.draw = ImageDraw.Draw(self.image)
            self.refresh_canvas()

    def refresh_canvas(self):
        """Refresh canvas display from PIL image."""
        self.canvas.delete('all')
        # Convert PIL image to PhotoImage for canvas
        photo = tk.PhotoImage(image=self.image)
        self.canvas.create_image(0, 0, image=photo, anchor='nw')
        self.canvas.image = photo

    def save_drawing(self):
        """Save the current drawing."""
        try:
            file_path = filedialog.asksaveasfilename(
                defaultextension=".png",
                filetypes=[("PNG files", "*.png"), ("All files", "*.*")],
                initialdir="outputs"
            )
            if file_path:
                self.image.save(file_path)
                messagebox.showinfo("Success", f"Drawing saved to:\n{file_path}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save drawing:\n{e}")


if __name__ == '__main__':
    root = tk.Tk()
    app = HandwrittenDigitApp(root)
    root.mainloop()

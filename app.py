
import sys
import io
import os
from pathlib import Path
import base64
import tempfile

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

from flask import Flask, render_template_string, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))
try:
    from explainability import apply_gradcam_simple, create_simple_heatmap
    EXPLAINABILITY_AVAILABLE = True
except:
    EXPLAINABILITY_AVAILABLE = False
    print("  Explainability not available")

app = Flask(__name__)
CORS(app)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Human Detection System with Explainability</title>
    <meta charset="UTF-8">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
            color: #fff;
        }
        .container {
            max-width: 1600px;
            margin: 0 auto;
            background: rgba(255, 255, 255, 0.95);
            border-radius: 20px;
            padding: 30px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            color: #333;
        }
        h1 { 
            color: #667eea; 
            text-align: center;
            margin-bottom: 10px;
            font-size: 2.5em;
        }
        .subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 30px;
        }
        .controls {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 30px;
        }
        .control-group {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 10px;
            border: 2px solid #e9ecef;
        }
        .control-group label {
            display: block;
            font-weight: bold;
            margin-bottom: 10px;
            color: #495057;
        }
        select, input[type="file"] {
            width: 100%;
            padding: 10px;
            border: 2px solid #dee2e6;
            border-radius: 5px;
            font-size: 14px;
        }
        .checkbox-group {
            display: flex;
            align-items: center;
            gap: 10px;
            margin-top: 10px;
        }
        input[type="checkbox"] {
            width: 20px;
            height: 20px;
        }
        .upload-area {
            border: 3px dashed #667eea;
            padding: 40px;
            text-align: center;
            border-radius: 10px;
            background: #f8f9fa;
            cursor: pointer;
            transition: all 0.3s;
            margin-bottom: 20px;
        }
        .upload-area:hover {
            background: #e9ecef;
            border-color: #764ba2;
        }
        button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 15px 30px;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            font-size: 16px;
            font-weight: bold;
            width: 100%;
            transition: transform 0.2s;
        }
        button:hover:not(:disabled) {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        }
        button:disabled {
            background: #ccc;
            cursor: not-allowed;
        }
        #status {
            text-align: center;
            padding: 15px;
            margin: 20px 0;
            border-radius: 8px;
            font-weight: bold;
        }
        .status-info { background: #d1ecf1; color: #0c5460; }
        .status-success { background: #d4edda; color: #155724; }
        .status-error { background: #f8d7da; color: #721c24; }
        .status-processing { background: #fff3cd; color: #856404; }
        #result {
            margin-top: 30px;
        }
        .result-grid {
            display: grid;
            grid-template-columns: 1fr 1fr 1fr;
            gap: 20px;
        }
        .result-box {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 10px;
            border: 2px solid #e9ecef;
        }
        .result-box h3 {
            color: #667eea;
            margin-bottom: 15px;
        }
        .result-box img, .result-box video {
            max-width: 100%;
            border-radius: 8px;
            box-shadow: 0 4px 8px rgba(0,0,0,0.1);
        }
        .stats {
            background: #e7f3ff;
            padding: 15px;
            border-radius: 8px;
            margin: 15px 0;
            border-left: 4px solid #667eea;
        }
        .detection-item {
            background: white;
            padding: 10px;
            margin: 5px 0;
            border-radius: 5px;
            border-left: 3px solid #667eea;
        }
        .hidden { display: none; }
        @media (max-width: 1200px) {
            .result-grid {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>Human Detection System</h1>
        <p class="subtitle">Advanced Detection with Explainability - Search and Rescue Application</p>
        
        <div class="controls">
            <div class="control-group">
                <label for="modelSelect">Select Model:</label>
                <select id="modelSelect">
                    <option value="yolov8s">YOLOv8s (Attention-Enhanced)</option>
                    <option value="faster_rcnn">Faster R-CNN (Attention-Enhanced)</option>
                    <option value="ssd">SSD (Attention-Enhanced)</option>
                </select>
            </div>
            <div class="control-group">
                <label for="fileInput">Upload Image/Video:</label>
                <div class="upload-area" id="uploadArea">
                    <p> Click or drag file here</p>
                    <p style="font-size: 12px; color: #666;">Supports: JPG, PNG, MP4, AVI</p>
                </div>
                <input type="file" id="fileInput" accept="image/*,video/*" style="display:none">
                <div class="checkbox-group">
                    <input type="checkbox" id="showExplainability" checked>
                    <label for="showExplainability">Show Explainability (Heatmap)</label>
                </div>
            </div>
        </div>
        
        <button onclick="processFile()" id="processBtn" disabled> Detect Humans</button>
        
        <div id="status" class="status-info hidden"></div>
        
        <div id="result"></div>
    </div>
    
    <script>
        const uploadArea = document.getElementById('uploadArea');
        const fileInput = document.getElementById('fileInput');
        const processBtn = document.getElementById('processBtn');
        const statusDiv = document.getElementById('status');
        const modelSelect = document.getElementById('modelSelect');
        const showExplainability = document.getElementById('showExplainability');
        
        uploadArea.addEventListener('click', () => fileInput.click());
        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });
        uploadArea.addEventListener('dragleave', () => {
            uploadArea.classList.remove('dragover');
        });
        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            if (e.dataTransfer.files.length > 0) {
                fileInput.files = e.dataTransfer.files;
                updateFileStatus();
            }
        });
        
        fileInput.addEventListener('change', updateFileStatus);
        
        function updateFileStatus() {
            if (fileInput.files.length > 0) {
                const file = fileInput.files[0];
                uploadArea.innerHTML = `
                    <p> <strong>${file.name}</strong></p>
                    <p style="font-size: 12px; color: #666;">${(file.size / 1024 / 1024).toFixed(2)} MB</p>
                `;
                processBtn.disabled = false;
            }
        }
        
        function showStatus(message, type = 'info') {
            statusDiv.textContent = message;
            statusDiv.className = `status-${type}`;
            statusDiv.classList.remove('hidden');
        }
        
        async function processFile() {
            const file = fileInput.files[0];
            if (!file) return;
            
            const formData = new FormData();
            formData.append('file', file);
            formData.append('model', modelSelect.value);
            formData.append('explainability', showExplainability.checked ? '1' : '0');
            
            processBtn.disabled = true;
            showStatus('Processing...', 'processing');
            
            try {
                const response = await fetch('/detect', {
                    method: 'POST',
                    body: formData
                });
                
                const data = await response.json();
                
                if (data.success) {
                    showStatus(` Complete! Detected ${data.human_count} human(s)`, 'success');
                    displayResults(data);
                } else {
                    showStatus(` Error: ${data.error}`, 'error');
                }
            } catch (error) {
                showStatus(` Error: ${error.message}`, 'error');
            } finally {
                processBtn.disabled = false;
            }
        }
        
        function displayResults(data) {
            const resultDiv = document.getElementById('result');
            const isVideo = data.is_video || false;
            
            let html = '<div class="result-grid">';
            
            // Original
            html += '<div class="result-box"><h3> Original</h3>';
            if (isVideo) {
                html += `<video controls><source src="data:video/mp4;base64,${data.input_video}" type="video/mp4"></video>`;
            } else {
                html += `<img src="data:image/jpeg;base64,${data.input_image}" alt="Original">`;
            }
            html += '</div>';
            
            // Detection
            html += '<div class="result-box"><h3> Human Detection</h3>';
            if (isVideo) {
                html += `<video controls><source src="data:video/mp4;base64,${data.output_video}" type="video/mp4"></video>`;
            } else {
                html += `<img src="data:image/jpeg;base64,${data.image}" alt="Detection">`;
            }
            html += '</div>';
            
            // Explainability
            if (data.explainability_image) {
                html += '<div class="result-box"><h3> Explainability (Heatmap)</h3>';
                html += `<img src="data:image/jpeg;base64,${data.explainability_image}" alt="Explainability">`;
                html += '<p style="font-size: 12px; color: #666; margin-top: 10px;">Red areas show where the model focuses when detecting humans</p>';
                html += '</div>';
            }
            
            html += '</div>';
            
            // Stats
            html += '<div class="stats">';
            html += `<div><strong>Humans Detected:</strong> ${data.human_count}</div>`;
            if (data.detections && data.detections.length > 0) {
                html += '<h4 style="margin-top: 15px;">Detection Details:</h4>';
                data.detections.forEach((det, idx) => {
                    html += `<div class="detection-item">`;
                    html += `<strong>Human #${idx + 1}</strong> - Confidence: ${(det.confidence * 100).toFixed(1)}%`;
                    html += `</div>`;
                });
            }
            html += '</div>';
            
            resultDiv.innerHTML = html;
        }
    </script>
</body>
</html>
"""

models_cache = {}

def get_model(model_name='yolov8s'):
    """Load model by name."""
    if model_name in models_cache:
        return models_cache[model_name]
    
    model_map = {
        'yolov8s': 'yolov8s.pt',
        'faster_rcnn': 'runs/train/faster_rcnn_attention/weights/best.pt',
        'ssd': 'runs/train/ssd_attention/weights/best.pt'
    }
    
    model_path = model_map.get(model_name, 'yolov8s.pt')
    
    if model_name != 'yolov8s':
        trained_path = Path(model_path)
        if not trained_path.exists():
            model_path = 'yolov8s.pt'
            print(f"{model_name} not trained yet, using YOLOv8s")
    
    try:
        model = YOLO(model_path)
        models_cache[model_name] = model
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        try:
            model = YOLO("yolov8s.pt") 
            models_cache[model_name] = model
            return model
        except:
            return None

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/detect', methods=['POST'])
def detect():
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file provided'})
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'Empty file'})
        
        model_name = request.form.get('model', 'yolov8s')
        show_explain = request.form.get('explainability', '0') == '1'
        is_video = file.content_type and file.content_type.startswith('video/')
        
        if is_video:
            temp_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            file.save(temp_path.name)
            
            model = get_model(model_name)
            if model is None:
                return jsonify({'success': False, 'error': 'Model not available'})
            
            cap = cv2.VideoCapture(temp_path.name)
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            output_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path.name, fourcc, fps, (width, height))
            
            total_humans = 0
            all_detections = []
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                results = model.predict(source=frame, imgsz=640, conf=0.25, verbose=False)
                
                human_detections = []
                annotated = frame.copy()
                
                if len(results) > 0 and results[0].boxes is not None:
                    for box in results[0].boxes:
                        if int(box.cls[0]) == 0:  
                            human_detections.append(box)
                            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                            conf = float(box.conf[0])
                            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            cv2.putText(annotated, f'Human {conf:.2f}', (x1, y1-10),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                            all_detections.append({'confidence': conf})
                
                total_humans += len(human_detections)
                out.write(annotated)
            
            cap.release()
            out.release()
            
            with open(temp_path.name, 'rb') as f:
                input_video = base64.b64encode(f.read()).decode('utf-8')
            with open(output_path.name, 'rb') as f:
                output_video = base64.b64encode(f.read()).decode('utf-8')
            
            os.unlink(temp_path.name)
            os.unlink(output_path.name)
            
            return jsonify({
                'success': True,
                'human_count': total_humans,
                'is_video': True,
                'input_video': input_video,
                'output_video': output_video,
                'detections': all_detections[:10]
            })
        else:
            file_bytes = np.frombuffer(file.read(), np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
            if img is None:
                return jsonify({'success': False, 'error': 'Invalid image'})
            
            _, buffer_orig = cv2.imencode('.jpg', img)
            input_image = base64.b64encode(buffer_orig).decode('utf-8')
            
            model = get_model(model_name)
            if model is None:
                return jsonify({'success': False, 'error': 'Model not available'})
            
            results = model.predict(source=img, imgsz=640, conf=0.25, verbose=False)
            
            human_detections = []
            annotated = img.copy()
            detections = []
            
            if len(results) > 0 and results[0].boxes is not None:
                for box in results[0].boxes:
                    if int(box.cls[0]) == 0: 
                        human_detections.append(box)
                        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                        conf = float(box.conf[0])
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(annotated, f'Human {conf:.2f}', (x1, y1-10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                        detections.append({'confidence': conf})
            
            _, buffer = cv2.imencode('.jpg', annotated)
            img_str = base64.b64encode(buffer).decode('utf-8')
            
            explainability_image = None
            if show_explain and EXPLAINABILITY_AVAILABLE:
                try:
                    heatmap_img, _ = apply_gradcam_simple(model, img, 'yolo')
                    _, buffer_exp = cv2.imencode('.jpg', heatmap_img)
                    explainability_image = base64.b64encode(buffer_exp).decode('utf-8')
                except Exception as e:
                    print(f"Explainability error: {e}")
            
            return jsonify({
                'success': True,
                'human_count': len(human_detections),
                'image': img_str,
                'input_image': input_image,
                'detections': detections,
                'explainability_image': explainability_image
            })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    print("="*70)
    print(" Human Detection Web App with Explainability")
    print("="*70)
    print("\nDetects only humans")
    print("Multiple model support")
    print(" Image and video support")
    print(" Explainability (Grad-CAM heatmap)")
    print("\n Starting server...")
    print("   Open: http://localhost:5000")
    print("\n  Press Ctrl+C to stop")
    print("="*70)
    app.run(host='0.0.0.0', port=5000, debug=True)

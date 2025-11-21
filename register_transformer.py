
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

try:
    from models.attention.transformer_attention import TransformerAttention
    import ultralytics.nn.modules as ult_modules
    
    if not hasattr(ult_modules, 'TransformerAttention'):
        ult_modules.TransformerAttention = TransformerAttention
        print(" TransformerAttention registered")
    else:
        print(" TransformerAttention already registered")
        
    if hasattr(ult_modules, '__all__'):
        if 'TransformerAttention' not in ult_modules.__all__:
            ult_modules.__all__.append('TransformerAttention')
    
except Exception as e:
    print(f"  Could not register TransformerAttention: {e}")


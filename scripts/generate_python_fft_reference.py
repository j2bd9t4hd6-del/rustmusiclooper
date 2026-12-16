"""Compare Python (scipy/duccfft) and Rust (duccfft) FFT outputs."""
import numpy as np
from scipy.fft import fft, rfft
import json
import sys

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.complexfloating):
            return [float(obj.real), float(obj.imag)]
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        return super().default(obj)

def generate_test_data():
    """Generate test data for FFT comparison."""
    data = {}
    
    # Test 1: c2c f64, 2048 points
    np.random.seed(42)
    n = 2048
    x = np.random.randn(n) + 1j * np.random.randn(n)
    data['c2c_f64_2048_input'] = [[float(c.real), float(c.imag)] for c in x]
    data['c2c_f64_2048_output'] = [[float(c.real), float(c.imag)] for c in fft(x)]
    
    # Test 2: c2c f64, 384 points
    n = 384
    x = np.random.randn(n) + 1j * np.random.randn(n)
    data['c2c_f64_384_input'] = [[float(c.real), float(c.imag)] for c in x]
    data['c2c_f64_384_output'] = [[float(c.real), float(c.imag)] for c in fft(x)]
    
    # Test 3: r2c f64, 2048 points
    n = 2048
    x = np.random.randn(n)
    data['r2c_f64_2048_input'] = [float(v) for v in x]
    data['r2c_f64_2048_output'] = [[float(c.real), float(c.imag)] for c in rfft(x)]
    
    # Test 4: r2c f64, 384 points
    n = 384
    x = np.random.randn(n)
    data['r2c_f64_384_input'] = [float(v) for v in x]
    data['r2c_f64_384_output'] = [[float(c.real), float(c.imag)] for c in rfft(x)]
    
    return data

def main():
    data = generate_test_data()
    output_file = sys.argv[1] if len(sys.argv) > 1 else "python_fft_reference.json"
    with open(output_file, 'w') as f:
        json.dump(data, f)
    print(f"Saved Python FFT reference to {output_file}")
    print(f"Keys: {list(data.keys())}")

if __name__ == '__main__':
    main()

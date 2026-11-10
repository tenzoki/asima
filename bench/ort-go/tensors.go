package main

import (
	"fmt"
	"math"

	ort "github.com/yalue/onnxruntime_go"
)

// onesTensor builds an all-ones attention mask of the element type the graph
// declares: int64 for the exports ax-k2-1 built, float16 for the published
// SaT model, float32 for its quantised export (ax:pkg/satchunk/sat_onnx.go).
func onesTensor(shape ort.Shape, n int, dtype ort.TensorElementDataType) (ort.Value, error) {
	switch dtype {
	case ort.TensorElementDataTypeInt64:
		ones := make([]int64, n)
		for i := range ones {
			ones[i] = 1
		}
		t, err := ort.NewTensor(shape, ones)
		if err != nil {
			return nil, fmt.Errorf("NewTensor attention_mask: %w", err)
		}
		return t, nil
	case ort.TensorElementDataTypeFloat:
		ones := make([]float32, n)
		for i := range ones {
			ones[i] = 1
		}
		t, err := ort.NewTensor(shape, ones)
		if err != nil {
			return nil, fmt.Errorf("NewTensor attention_mask: %w", err)
		}
		return t, nil
	case ort.TensorElementDataTypeFloat16:
		data := make([]byte, 2*n)
		for i := 0; i < n; i++ {
			// 1.0 in IEEE half precision, little-endian.
			data[2*i], data[2*i+1] = 0x00, 0x3C
		}
		t, err := ort.NewCustomDataTensor(shape, data, ort.TensorElementDataTypeFloat16)
		if err != nil {
			return nil, fmt.Errorf("NewCustomDataTensor attention_mask: %w", err)
		}
		return t, nil
	}
	return nil, fmt.Errorf("attention_mask has element type %v; this runner feeds int64, float32 or float16", dtype)
}

// readRows reads an output of `seq` rows of `width` scores each, from a
// float32 tensor or a float16 custom tensor, into float32 rows.
func readRows(value ort.Value, seq, width int) ([][]float32, error) {
	want := seq * width
	var flat []float32
	switch t := value.(type) {
	case *ort.Tensor[float32]:
		data := t.GetData()
		if len(data) < want {
			return nil, fmt.Errorf("logits hold %d floats, want %d", len(data), want)
		}
		flat = data[:want]
	case *ort.CustomDataTensor:
		raw := t.GetData()
		if len(raw) < 2*want {
			return nil, fmt.Errorf("logits hold %d bytes, want %d", len(raw), 2*want)
		}
		flat = make([]float32, want)
		for i := range flat {
			flat[i] = f16ToF32(uint16(raw[2*i]) | uint16(raw[2*i+1])<<8)
		}
	default:
		return nil, fmt.Errorf("unexpected logits tensor type %T", value)
	}
	rows := make([][]float32, seq)
	for i := range rows {
		row := make([]float32, width)
		copy(row, flat[i*width:(i+1)*width])
		rows[i] = row
	}
	return rows, nil
}

// f16ToF32 widens an IEEE half-precision bit pattern.
func f16ToF32(bits uint16) float32 {
	sign := uint32(bits>>15) << 31
	exponent := uint32(bits>>10) & 0x1F
	mantissa := uint32(bits & 0x3FF)
	switch exponent {
	case 0:
		if mantissa == 0 {
			return math.Float32frombits(sign)
		}
		// A subnormal half: normalise it.
		exponent = 127 - 15 + 1
		for mantissa&0x400 == 0 {
			mantissa <<= 1
			exponent--
		}
		mantissa &= 0x3FF
		return math.Float32frombits(sign | exponent<<23 | mantissa<<13)
	case 0x1F:
		return math.Float32frombits(sign | 0xFF<<23 | mantissa<<13)
	}
	return math.Float32frombits(sign | (exponent+127-15)<<23 | mantissa<<13)
}

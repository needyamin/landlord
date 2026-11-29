// signal_demo.mt — convolution, windows, smoothing and peak detection.
//
// Run from the package root:  spid3r run examples/signal_demo.mt

import "src/lib" as ll;

fn main() {
    // a synthetic two-tone signal with a spike, sampled at 100 Hz for 2 s
    let n = 256;   // power of two for the radix-2 FFT below
    let t = ll.linspace(0.0, 2.0, n, true);
    let clean = ll.add(
        ll.sin(ll.multiply(t, 6.283185307179586 * 3.0)),
        ll.multiply(ll.sin(ll.multiply(t, 6.283185307179586 * 11.0)), 0.4)
    );
    println("== clean signal: 3 Hz + 11 Hz, 256 samples ==");
    println("rms = " + string(ll.rms(clean)));

    println("");
    println("== window functions (n = 9) ==");
    println("hann     " + ll.hann(9).str());
    println("hamming  " + ll.hamming(9).str());
    println("blackman " + ll.blackman(9).str());
    println("bartlett " + ll.bartlett(9).str());
    println("kaiser   " + ll.kaiser(9, 8.6).str());

    println("");
    println("== convolution ==");
    let kernel = ll.array(list(0.25, 0.5, 0.25), null);   // 3-point smoothing
    let smooth = ll.convolution(clean, kernel, "same");
    println("smoothing kernel " + kernel.str());
    println("energy before = " + string(ll.sum(ll.multiply(clean, clean), null)));
    println("energy after  = " + string(ll.sum(ll.multiply(smooth, smooth), null)));

    println("");
    println("== moving median removes spikes ==");
    let spiked = ll.copy(clean);
    ll.set_slice(spiked, list(list(50, 51)), 9.0);
    ll.set_slice(spiked, list(list(120, 121)), -9.0);
    let med = ll.moving_median(spiked, 5);
    println("spike at 50 before = " + string(ll.get1(spiked, 50)) + ", after = " + string(ll.get1(med, 50)));

    println("");
    println("== detrending ==");
    let drifting = ll.add(clean, ll.multiply(t, 5.0));
    let flat = ll.detrend(drifting);
    println("mean before = " + string(ll.mean(drifting, null)));
    println("mean after  = " + string(ll.mean(flat, null)));

    println("");
    println("== peak detection ==");
    let pulses = ll.array(list(0.0, 0.2, 1.0, 0.2, 0.0, 0.0, 0.6, 1.0, 0.6, 0.0, 0.0, 1.0, 0.1), null);
    let peaks = ll.find_peaks(pulses, 0.9, 2).unwrap();
    println("signal      " + pulses.str());
    println("peak indices " + peaks["indices"].str());
    println("peak heights " + peaks["heights"].str());
    println("zero crossings " + string(ll.zero_crossings(clean)));

    println("");
    println("== resampling and the FFT frequency grid ==");
    let coarse = ll.resample_linear(clean, 50);
    println("256 -> 50 samples, length " + string(coarse.size()));
    println("fftfreq(8, d=0.5) " + ll.fft_freq(8, 0.5).str());

    println("");
    println("== spectrum peak (via the FFT in numerics) ==");
    let spec = ll.fft_mag(ll.fft(ll.multiply(clean, ll.hann(n))));
    let k = ll.argmax(ll.slice(spec, list(list(1, 100))));
    let freqs = ll.fft_freq(n, 2.0 / float(n));
    println("dominant bin = " + string(k + 1) + " -> " + ll.fmt_float(ll.get1(freqs, k + 1), 2) + " Hz");
}

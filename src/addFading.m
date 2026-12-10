function [y, actualSnrDb] = addFading(x, m, snrDb, fs)
% addFading Applies block-fading Nakagami-m channel (m=1 -> Rayleigh) plus AWGN
% scaled to achieve target snrDb relative to the faded signal power.
%
% Inputs:
%   x           - 1D audio signal vector (e.g., 48000 x 1)
%   m           - Nakagami-m shape parameter (m = 1 -> Rayleigh; m > 1 -> Rician-like; m < 1 -> severe fading)
%   snrDb       - Target Signal-to-Noise Ratio in dB relative to faded signal power
%   fs          - Sampling rate in Hz (optional; defaults to cfg.fs = 16000)
%
% Outputs:
%   y           - Faded + noisy 1D column vector of exact length numel(x)
%   actualSnrDb - Measured post-mixing SNR in dB (10 * log10(P_faded / P_noise))

    if nargin < 2 || isempty(m),     m     = 1;  end
    if nargin < 3 || isempty(snrDb), snrDb = 20; end
    if nargin < 4 || isempty(fs)
        cfg = config();
        fs  = cfg.fs;
    end

    x = x(:);
    N = numel(x);

    % 1. Generate block-wise Nakagami-m fading envelope (~20 ms coherence blocks)
    blk = round(0.02 * fs);
    nb  = ceil(N / blk);
    h   = sqrt(gamrnd(m, 1 / m, nb, 1)); % E[h^2] = 1
    h   = repelem(h, blk);
    h   = h(1:N);

    xf = h .* x; % Faded signal

    % 2. Generate AWGN scaled to hit target SNR on the faded signal
    w = randn(N, 1);
    sigPower        = mean(xf.^2) + eps;
    noisePower      = mean(w.^2) + eps;
    targetLinearSnr = 10^(snrDb / 10);

    w = w * sqrt(sigPower / (targetLinearSnr * noisePower));
    y = xf + w;

    if nargout > 1
        actualSnrDb = 10 * log10(mean(xf.^2) / mean(w.^2));
    end
end
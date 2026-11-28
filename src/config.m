function cfg = config()
    % Audio standardization
    cfg.fs           = 16000;                  % Target sampling rate (Hz)
    cfg.clipSec      = 3.0;                    % Fixed clip duration (seconds)
    cfg.numSamples   = cfg.fs * cfg.clipSec;   % 48,000 samples per clip

    % Framing & windowing
    cfg.frameMs      = 25;                     % General feature frame length (ms)
    cfg.hopMs        = 10;                     % Frame hop / step size (ms)
    cfg.pitchFrameMs = 40;                     % Longer frame for pitch detection (ms)

    % Pitch & spectral parameters
    cfg.fmin         = 60;                     % Minimum pitch search frequency (Hz)
    cfg.fmax         = 500;                    % Maximum pitch search frequency (Hz)
    cfg.numMFCC      = 13;                     % Number of MFCC coefficients

    % Class labels
    cfg.classes      = {'Speech', 'Music', 'Noise'};
end
function cfg = config()
    % Audio standardization
    cfg.fs           = 16000;                  % Sampling rate (Hz)
    cfg.clipSec      = 3.0;                    % Fixed clip duration (s)
    cfg.numSamples   = cfg.fs * cfg.clipSec;   % 48,000 samples

    % Framing & windowing
    cfg.frameMs      = 25;                     % General feature frame (ms)
    cfg.hopMs        = 10;                     % Hop size (ms)
    cfg.pitchFrameMs = 40;                     % Pitch detection frame (ms)

    % Pitch & spectral settings
    cfg.fmin         = 60;                     % Min fundamental frequency (Hz)
    cfg.fmax         = 500;                    % Max fundamental frequency (Hz)
    cfg.numMFCC      = 13;                     % Number of MFCC coefficients
    cfg.numMelFilt   = 26;                     % Number of Mel filterbank channels
    cfg.nfft         = 512;                    % FFT size for spectral/MFCC features

    % Class definitions
    cfg.classes      = {'Speech', 'Music', 'Noise'};
end
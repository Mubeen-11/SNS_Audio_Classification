% phase0_smoke_test.m
% Verifies dataset paths, config.m constants, audioread (.wav & .flac),
% and time/frequency plotting for UrbanSound8K and LibriSpeech dev-clean.

clear; clc; close all;

% Ensure src/ is on the path and load global config
scriptDir = fileparts(mfilename('fullpath'));
addpath(scriptDir);
cfg = config();

projectRoot = fileparts(scriptDir);
usDir       = fullfile(projectRoot, 'data', 'UrbanSound8K');
speechDir   = fullfile(projectRoot, 'data', 'Speech', 'LibriSpeech', 'dev-clean');

% Fallback check in case Speech files were placed directly under data/Speech
if ~isfolder(speechDir)
    speechDir = fullfile(projectRoot, 'data', 'Speech');
end

% 1. Locate sample files recursively
usFiles     = dir(fullfile(usDir, 'fold*', '*.wav'));
speechFiles = dir(fullfile(speechDir, '**', '*.flac'));

assert(~isempty(usFiles), 'No .wav files found in %s. Check folder path.', usDir);
assert(~isempty(speechFiles), 'No .flac files found in %s. Check folder path.', speechDir);

usSample     = fullfile(usFiles(1).folder, usFiles(1).name);
speechSample = fullfile(speechFiles(1).folder, speechFiles(1).name);

% 2. Read audio files and inspect native properties
[x_us, fs_us] = audioread(usSample);
[x_sp, fs_sp] = audioread(speechSample);

fprintf('--- Phase 0 Dataset Check ---\n');
fprintf('UrbanSound8K sample : %s (found %d total)\n', usFiles(1).name, numel(usFiles));
fprintf('  Native Fs: %d Hz | Channels: %d | Duration: %.2f s\n', ...
    fs_us, size(x_us, 2), size(x_us, 1)/fs_us);

fprintf('LibriSpeech sample  : %s (found %d total)\n', speechFiles(1).name, numel(speechFiles));
fprintf('  Native Fs: %d Hz | Channels: %d | Duration: %.2f s\n', ...
    fs_sp, size(x_sp, 2), size(x_sp, 1)/fs_sp);

% Convert to mono for plotting
x_us_mono = mean(x_us, 2);
x_sp_mono = mean(x_sp, 2);

% 3. Plot Waveforms and Spectrograms side-by-side
figure('Name', 'Phase 0 Smoke Test: UrbanSound8K vs LibriSpeech', 'Position', [100 100 1100 650]);

% Top-Left: UrbanSound8K Waveform
subplot(2, 2, 1);
t_us = (0:length(x_us_mono)-1) / fs_us;
plot(t_us, x_us_mono);
xlabel('Time (s)'); ylabel('Amplitude');
title(['UrbanSound8K Waveform: ', usFiles(1).name], 'Interpreter', 'none');
grid on;

% Bottom-Left: UrbanSound8K Spectrogram
subplot(2, 2, 3);
win_us  = hamming(round(cfg.frameMs/1000 * fs_us));
hop_us  = round(cfg.hopMs/1000 * fs_us);
nfft_us = max(cfg.nfft, 2^nextpow2(length(win_us)));
spectrogram(x_us_mono, win_us, length(win_us)-hop_us, nfft_us, fs_us, 'yaxis');
title('UrbanSound8K Spectrogram');

% Top-Right: LibriSpeech Waveform
subplot(2, 2, 2);
t_sp = (0:length(x_sp_mono)-1) / fs_sp;
plot(t_sp, x_sp_mono);
xlabel('Time (s)'); ylabel('Amplitude');
title(['LibriSpeech Waveform: ', speechFiles(1).name], 'Interpreter', 'none');
grid on;

% Bottom-Right: LibriSpeech Spectrogram
subplot(2, 2, 4);
win_sp  = hamming(round(cfg.frameMs/1000 * fs_sp));
hop_sp  = round(cfg.hopMs/1000 * fs_sp);
nfft_sp = max(cfg.nfft, 2^nextpow2(length(win_sp)));
spectrogram(x_sp_mono, win_sp, length(win_sp)-hop_sp, nfft_sp, fs_sp, 'yaxis');
title('LibriSpeech Spectrogram');

fprintf('Smoke test passed! Both datasets are readable and ready for Phase 1.\n');
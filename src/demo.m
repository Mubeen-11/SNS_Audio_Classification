% demo.m
% Interactive Viva Demonstration Script:
% Classifies an audio file (or live 3-second microphone recording) and plots
% the time-domain waveform, spectrogram + pitch contour, and class probabilities.

clear; clc; close all;

scriptDir   = fileparts(mfilename('fullpath'));
projectRoot = fileparts(scriptDir);
addpath(scriptDir);

load(fullfile(projectRoot, 'models', 'trained_audio_nn.mat'), 'bestNet', 'mu', 'sg', 'cfg');
filters = designFilters(cfg.fs);

fprintf('=== Audio Classification Live Demo ===\n');
fprintf('1. Choose an audio file (.wav / .flac)\n');
fprintf('2. Record 3 seconds from microphone\n');
choice = input('Select option (1 or 2): ');

if choice == 2
    recObj = audiorecorder(cfg.fs, 16, 1);
    fprintf('Recording for %.1f seconds... Speak/play sound now!\n', cfg.clipSec);
    recordblocking(recObj, cfg.clipSec);
    fprintf('Recording finished.\n');
    xRec = getaudiodata(recObj);

    dataDir = fullfile(projectRoot, 'data');
    if ~isfolder(dataDir), mkdir(dataDir); end
    tempFile = fullfile(dataDir, 'live_mic_capture.wav');
    audiowrite(tempFile, xRec, cfg.fs);

    targetFile = tempFile;
    [~, displayName, ext] = fileparts(targetFile);
    displayName = [displayName ext];
else
    [file, path] = uigetfile({'*.wav;*.flac', 'Audio Files (*.wav, *.flac)'}, ...
        'Select Audio Clip', fullfile(projectRoot, 'data'));
    if isequal(file, 0)
        disp('Demo cancelled.');
        return;
    end
    targetFile  = fullfile(path, file);
    displayName = file;
end

% Run end-to-end classification & play preprocessed audio
[predLabel, confidence, probs, xClean] = classifyAudio(targetFile, bestNet, mu, sg, cfg, filters);
soundsc(xClean, cfg.fs);

fprintf('\n>>> Prediction: %s (Confidence: %.2f%%) <<<\n', predLabel, confidence * 100);
fprintf('Probabilities -> Speech: %.1f%% | Music: %.1f%% | Noise: %.1f%%\n', ...
    probs(1)*100, probs(2)*100, probs(3)*100);

% Compute pitch contour for spectrogram overlay
fr40 = frameSignal(xClean, cfg.fs, cfg.pitchFrameMs, cfg.hopMs, true);
[f0C, vF] = pitchTrack(fr40, cfg.fs, 'acf', cfg.fmin, cfg.fmax);
tFr = ((0:size(fr40,2)-1) * cfg.hopMs + cfg.pitchFrameMs/2) / 1000;
f0C(~vF) = NaN;

% Visualization Dashboard
fig = figure('Name', 'Live Audio Classification Demo', 'Position', [100 100 1050 620]);

% 1. Preprocessed Waveform
subplot(2, 2, 1);
t = (0:numel(xClean)-1) / cfg.fs;
plot(t, xClean, 'LineWidth', 1.1);
xlabel('Time (s)'); ylabel('Normalized Amplitude');
title(['Preprocessed Waveform: ' displayName], 'Interpreter', 'none');
grid on;

% 2. Spectrogram with Pitch Contour Overlay
subplot(2, 2, 3);
win = hamming(round(cfg.frameMs/1000 * cfg.fs));
hop = round(cfg.hopMs/1000 * cfg.fs);
spectrogram(xClean, win, length(win)-hop, cfg.nfft, cfg.fs, 'yaxis');
hold on;
plot(tFr, f0C / 1000, 'w.', 'MarkerSize', 8); % Overlay F0 in kHz
title('Spectrogram with Detected Pitch Contour (White Dots)');

% 3. Softmax Class Confidence Bars
subplot(2, 2, [2 4]);
b = bar(probs * 100, 0.55);
b.FaceColor = 'flat';
b.CData = [0.2 0.6 0.85; 0.3 0.75 0.45; 0.85 0.45 0.25];
set(gca, 'XTickLabel', cfg.classes, 'FontSize', 12);
ylim([0 110]); ylabel('Confidence (%)');
title(sprintf('Predicted Class: %s (%.1f%%)', upper(predLabel), confidence*100), 'FontSize', 14);
grid on;

for k = 1:3
    text(k, probs(k)*100 + 3, sprintf('%.1f%%', probs(k)*100), ...
        'HorizontalAlignment', 'center', 'FontWeight', 'bold', 'FontSize', 11);
end
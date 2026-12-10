% main.m
% Master execution script for the NUST CEME Signals & Systems Lab Project:
% "Audio Classification (Speech / Music / Noise)"

clear; clc; close all;
scriptDir = fileparts(mfilename('fullpath'));
addpath(scriptDir);

fprintf('============================================================\n');
fprintf('  SNS Fall 2026 Project: Audio Classification Pipeline\n');
fprintf('============================================================\n\n');

run_phase1;   % Build balanced manifest & leak-free group splits
run_phase2;   % Plot Butterworth filter magnitude responses
run_phase8;   % Extract 69-D features (+ train pitch shift) & fit scaler
run_phase9;   % Train MLP architectures & save best model
run_phase10;  % Clean test evaluation & confusion matrix
run_phase11;  % Rayleigh & Nakagami-m fading channel SNR sweep
evalFilters;  % Filter comparison study (BP vs LP vs HP vs None)
benchPitch;   % Pitch detector benchmark (ACF vs Cepstrum vs HPS)

fprintf('\nAll pipelines and report experiments completed! Check /results.\n');
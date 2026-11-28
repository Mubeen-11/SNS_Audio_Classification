function record_demo_clips()
    cfg = config();
    outDir = fullfile('data', 'demo_clips');
    if ~exist(outDir, 'dir'), mkdir(outDir); end

    recObj = audiorecorder(cfg.fs, 16, 1); % 16 kHz, 16-bit, Mono
    durationSec = 4; % 4 seconds per clip

    fprintf('Recording %d-second clips at %d Hz.\n', durationSec, cfg.fs);
    while true
        label = input('Enter class prefix (speech / music / noise) or q to quit: ', 's');
        if strcmpi(label, 'q'), break; end
        if ~ismember(lower(label), {'speech', 'music', 'noise'})
            fprintf('Invalid label. Use speech, music, or noise.\n');
            continue;
        end

        timestamp = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));
        filename = fullfile(outDir, sprintf('%s_%s.wav', lower(label), timestamp));

        input('Press ENTER to start recording...', 's');
        fprintf('Recording for %d seconds... Speak/play audio now!\n', durationSec);
        recordblocking(recObj, durationSec);
        fprintf('Done!\n');

        y = getaudiodata(recObj);
        audiowrite(filename, y, cfg.fs);
        fprintf('Saved: %s\n\n', filename);
    end
end
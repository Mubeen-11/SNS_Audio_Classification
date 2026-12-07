function feat = pitchFeatures(f0Contour, voicedFlags)
% pitchFeatures Summarizes F0 contour into [meanF0, stdF0, voicedRatio].
%
% Inputs:
%   f0Contour   - 1 x nFrames row vector of F0 values in Hz (0 if unvoiced)
%   voicedFlags - 1 x nFrames logical vector indicating voiced frames
%
% Output:
%   feat        - 1 x 3 row vector: [meanF0, stdF0, voicedRatio]

    voicedRatio = mean(double(voicedFlags));
    voicedF0    = f0Contour(voicedFlags);

    if isempty(voicedF0)
        meanF0 = 0;
        stdF0  = 0;
    elseif isscalar(voicedF0)
        meanF0 = voicedF0(1);
        stdF0  = 0;
    else
        meanF0 = mean(voicedF0);
        stdF0  = std(voicedF0);
    end

    feat = [meanF0, stdF0, voicedRatio];
end
function [alignedSourceData, alignedTargetData] = applyEA_scaling_parameter(sourceData, targetData, alpha)
% applyEA - Applies Euclidean Alignment with a scaling parameter.

if nargin < 3
    alpha = 1; % Default scaling parameter
end

nChan = size(sourceData, 1);
nTrialsSource = size(sourceData, 4);

% Compute mean over trials for source data
meanSource = mean(sourceData, 4);

% Compute the grand mean of source data
grandMeanSource = mean(meanSource, 3);

% Align source data
alignedSourceData = zeros(size(sourceData));
for tr = 1:nTrialsSource
    alignedSourceData(:, :, :, tr) = sourceData(:, :, :, tr) - alpha * (meanSource - grandMeanSource);
end

% Align target data
meanTarget = mean(targetData, 4);
alignedTargetData = zeros(size(targetData));
for tr = 1:size(targetData, 4)
    alignedTargetData(:, :, :, tr) = targetData(:, :, :, tr) - alpha * (meanTarget - grandMeanSource);
end
end

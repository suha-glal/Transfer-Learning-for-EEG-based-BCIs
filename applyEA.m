function [alignedSourceData, alignedTargetData] = applyEA(sourceData, targetData)
% applyEA - Applies Euclidean Alignment to source and target data.

nChan = size(sourceData, 1);
nTrialsSource = size(sourceData, 4);

% Compute mean over trials for source data
meanSource = mean(sourceData, 4);

% Compute the grand mean of source data
grandMeanSource = mean(meanSource, 3);

% Align source data
alignedSourceData = zeros(size(sourceData));
for tr = 1:nTrialsSource
    alignedSourceData(:, :, :, tr) = sourceData(:, :, :, tr) - meanSource + grandMeanSource;
end

% Align target data
meanTarget = mean(targetData, 4);
alignedTargetData = zeros(size(targetData));
for tr = 1:size(targetData, 4)
    alignedTargetData(:, :, :, tr) = targetData(:, :, :, tr) - meanTarget + grandMeanSource;
end
end

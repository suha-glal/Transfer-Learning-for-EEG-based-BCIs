% compare_alignment_methods.m
% This script compares multiple alignment methods (No Alignment, RPA, EA, CORAL)
% using Leave-One-Subject-Out cross-validation, visualizes the results, and
% saves them as a table.

clear; close all; clc;

% Add paths to required functions (adjust as necessary)

datapath = './data/';
% Get list of files for all subjects
flist = dir([datapath, 'P*.mat']);
if isempty(flist)
    error('Data not found. Please define the correct data path.');
end

% Initialize variables to store data, models, labels, and subject indices
allData = [];     % Data from all subjects
allModel = [];    % Model functions from all subjects
allLabels = {};   % Labels from all subjects
subjectIndices = []; % Subject indices corresponding to each trial

% Load and preprocess data for all subjects
for sk = 1:length(flist)
    fprintf('Loading %s\n', flist(sk).name);
    % Load data structures
    load([datapath, flist(sk).name]); % Assumes each file contains 'bciexp' structure
    % Preprocess data: segment, filter, downsample; define model
    [data, model] = preprocess(bciexp);
    % Store data and labels
    allData = cat(4, allData, data);
    allModel = cat(4, allModel, model);
    allLabels = [allLabels; bciexp.intention];
    subjectIndices = [subjectIndices; sk * ones(size(bciexp.intention))];
end

% Define alignment methods
alignmentMethods = {
    'No Alignment', @applyNoAlignment; 
    'RPA', @applyRPA;
    'EA', @applyEA;
    'CORAL', @applyCORAL
};

numMethods = size(alignmentMethods, 1);

% Structure to store performance
perf = struct();
for m = 1:numMethods
    perf(m).name = alignmentMethods{m,1};
    perf(m).label = allLabels;
    perf(m).prediction = cell(size(allLabels));
    perf(m).accuracy_per_subject = zeros(length(unique(subjectIndices)), 1);
end

uniqueSubjects = unique(subjectIndices);

% Perform Leave-One-Subject-Out cross-validation
for sk = 1:length(uniqueSubjects)
    fprintf('\nLOSO: Target Subject %d\n', uniqueSubjects(sk));
    testIdx = subjectIndices == uniqueSubjects(sk);
    trainIdx = subjectIndices ~= uniqueSubjects(sk);

    sourceData = allData(:, :, :, trainIdx);
    sourceModel = allModel(:, :, :, trainIdx);
    sourceLabels = allLabels(trainIdx);

    targetData = allData(:, :, :, testIdx);
    targetModel = allModel(:, :, :, testIdx);
    targetLabels = allLabels(testIdx);

    % For each method
    for m = 1:numMethods
        fprintf('  Applying %s...\n', perf(m).name);
        alignFun = alignmentMethods{m,2};

        % Align data
        [alignedSourceData, alignedTargetData] = alignFun(sourceData, targetData);

        % Train classifier on aligned source data
        T = filterspatially(alignedSourceData, sourceModel, sourceLabels);

        % Apply classifier to target data
        if strcmp(perf(m).name, 'EA') 
            predictions = applyfilter(T, alignedTargetData, targetModel);
        else
            predictions = applyfilter(T, targetData, targetModel);
        end

        perf(m).prediction(testIdx) = predictions;
        correct = strcmp(predictions, targetLabels);
        accuracy = sum(correct) / length(correct);
        perf(m).accuracy_per_subject(sk) = accuracy;
        fprintf('    Accuracy: %3.2f%%\n', accuracy*100);
    end
end

% Calculate overall accuracies
for m = 1:numMethods
    correct = strcmp(perf(m).prediction, perf(m).label);
    overall_accuracy = sum(correct) / length(correct);
    perf(m).overall_accuracy = overall_accuracy;
    fprintf('\nOverall accuracy with %s = %3.2f%%\n', perf(m).name, overall_accuracy * 100);
end

%% Visualization

% Create Figures directory if it does not exist
figuresPath = './Figures/';
if ~exist(figuresPath, 'dir')
    mkdir(figuresPath);
end

% Accuracies per subject
numSubjects = length(uniqueSubjects);
accuracies_matrix = zeros(numSubjects, numMethods);
for m = 1:numMethods
    accuracies_matrix(:, m) = perf(m).accuracy_per_subject * 100;
end

% Bar plot of overall accuracies
figure('Name','Overall Decoding Accuracy for Each Alignment Method');
bar([perf.overall_accuracy]*100);
set(gca, 'XTickLabel', {perf.name});
ylabel('Overall Accuracy (%)');
title('Overall Decoding Accuracy for Each Alignment Method');
grid on;
saveas(gcf, fullfile(figuresPath, 'OverallAccuracy.png'));

% Bar plot of per-subject accuracies
figure('Name','Decoding Accuracy per Subject');
bar(accuracies_matrix);
xlabel('Subject');
ylabel('Accuracy (%)');
legend({perf.name}, 'Location','best');
title('Decoding Accuracy per Subject for Each Alignment Method');
grid on;
saveas(gcf, fullfile(figuresPath, 'AccuracyPerSubject.png'));

% Boxplot of accuracies
figure('Name','Boxplot of Accuracies per Subject');
boxplot(accuracies_matrix, 'Labels', {perf.name});
ylabel('Accuracy (%)');
title('Distribution of Decoding Accuracies Across Subjects');
hold on;
for m = 1:numMethods
    mean_accuracy = mean(accuracies_matrix(:, m));
    median_accuracy = median(accuracies_matrix(:, m));
    plot(m, mean_accuracy, 'r*', 'MarkerSize', 10, 'LineWidth', 1.5); % Mark mean
    plot(m, median_accuracy, 'bo', 'MarkerSize', 10, 'LineWidth', 1.5); % Mark median
end
hold off;
grid on;
saveas(gcf, fullfile(figuresPath, 'BoxplotAccuracies.png'));

%% Save Results as a Table
filesPath = './Files/';
if ~exist(filesPath, 'dir')
    mkdir(filesPath);
end

subjectIDs = uniqueSubjects(:);
methodNames = {perf.name};
subjectAccuracyTable = array2table(accuracies_matrix, 'VariableNames', methodNames);
subjectAccuracyTable.Subject = subjectIDs;
subjectAccuracyTable = movevars(subjectAccuracyTable, 'Subject', 'before', methodNames{1});
overallAccuracies = [perf.overall_accuracy]' * 100;
overallRow = array2table(overallAccuracies', 'VariableNames', methodNames);
overallRow.Subject = "Overall";
overallRow = movevars(overallRow, 'Subject', 'before', methodNames{1});
resultTable = [subjectAccuracyTable; overallRow];
disp(resultTable);
writetable(resultTable, fullfile(filesPath, 'alignment_methods_comparison.csv'));
save(fullfile(filesPath, 'alignment_methods_comparison.mat'), 'resultTable', 'perf', 'accuracies_matrix');

fprintf('\nResults saved to %s and %s\n', fullfile(filesPath, 'alignment_methods_comparison.csv'), fullfile(filesPath, 'alignment_methods_comparison.mat'));

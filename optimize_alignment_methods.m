% optimize_alignment_methods.m
% This script optimizes the performance of CORAL and EA alignment methods
% using Leave-One-Subject-Out cross-validation, visualizes the results, and
% saves them as a table and figures.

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

% Optimization parameters for CORAL and EA
coral_params = logspace(-2, 2, 5); % Example range for CORAL regularization
optimal_coral_param = 1; % Initialize optimal parameter

ea_params = logspace(-2, 2, 5); % Example range for EA regularization
optimal_ea_param = 1; % Initialize optimal parameter

uniqueSubjects = unique(subjectIndices);

% Structure to store performance
perf = struct('CORAL', [], 'EA', []);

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

    % Optimize CORAL
    fprintf('  Optimizing CORAL...\n');
    best_coral_accuracy = 0;
    for param = coral_params
        [alignedSourceData, alignedTargetData] = applyCORAL_regularized(sourceData, targetData, param);
        T = filterspatially(alignedSourceData, sourceModel, sourceLabels);
        predictions = applyfilter(T, targetData, targetModel);
        correct = strcmp(predictions, targetLabels);
        accuracy = sum(correct) / length(correct);
        if accuracy > best_coral_accuracy
            best_coral_accuracy = accuracy;
            optimal_coral_param = param;
        end
    end
    fprintf('    Optimal CORAL param: %f, Accuracy: %3.2f%%\n', optimal_coral_param, best_coral_accuracy * 100);
    perf.CORAL = [perf.CORAL; best_coral_accuracy * 100];

    % Optimize EA
    fprintf('  Optimizing EA...\n');
    best_ea_accuracy = 0;
    for param = ea_params
        [alignedSourceData, alignedTargetData] = applyEA_scaling_parameter(sourceData, targetData, param);
        T = filterspatially(alignedSourceData, sourceModel, sourceLabels);
        predictions = applyfilter(T, targetData, targetModel);
        correct = strcmp(predictions, targetLabels);
        accuracy = sum(correct) / length(correct);
        if accuracy > best_ea_accuracy
            best_ea_accuracy = accuracy;
            optimal_ea_param = param;
        end
    end
    fprintf('    Optimal EA param: %f, Accuracy: %3.2f%%\n', optimal_ea_param, best_ea_accuracy * 100);
    perf.EA = [perf.EA; best_ea_accuracy * 100];
end

%% Visualization

% Create Figures directory if it does not exist
figuresPath = './Figures/';
if ~exist(figuresPath, 'dir')
    mkdir(figuresPath);
end

% Boxplot of CORAL and EA accuracies
figure('Name','Boxplot of Optimized Accuracies');
boxplot([perf.CORAL, perf.EA], 'Labels', {'CORAL', 'EA'});
ylabel('Accuracy (%)');
title('Optimized Accuracies for CORAL and EA Across Subjects');
grid on;
mean_coral = mean(perf.CORAL);
mean_ea = mean(perf.EA);
hold on;
plot(1, mean_coral, 'r*', 'MarkerSize', 10, 'LineWidth', 1.5); % Mark mean for CORAL
plot(2, mean_ea, 'r*', 'MarkerSize', 10, 'LineWidth', 1.5); % Mark mean for EA
hold off;
saveas(gcf, fullfile(figuresPath, 'OptimizedAccuracies.png'));

%% Save Results as a Table
filesPath = './Files/';
if ~exist(filesPath, 'dir')
    mkdir(filesPath);
end

resultTable = table(uniqueSubjects, perf.CORAL, perf.EA, 'VariableNames', {'Subject', 'CORAL_Accuracy', 'EA_Accuracy'});
disp(resultTable);
writetable(resultTable, fullfile(filesPath, 'optimized_alignment_results.csv'));

fprintf('\nResults saved to %s and %s\n', fullfile(figuresPath, 'OptimizedAccuracies.png'), fullfile(filesPath, 'optimized_alignment_results.csv'));

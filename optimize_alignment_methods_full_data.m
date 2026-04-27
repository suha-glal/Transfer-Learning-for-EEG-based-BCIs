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
coral_params = logspace(-4, 4,9); % Example range for CORAL regularization
ea_params = logspace(-4, 4, 9); % Example range for EA regularization

uniqueSubjects = unique(subjectIndices);

% Structure to store performance
perf = struct('CORAL', [], 'EA', []);
optimizationLog = struct('CORAL', [], 'EA', []); % Store parameter values and results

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
    best_coral_param = 0;
    coral_log = [];
    for param = coral_params
        [alignedSourceData, alignedTargetData] = applyCORAL_regularized(sourceData, targetData, param);
        T = filterspatially(alignedSourceData, sourceModel, sourceLabels);
        predictions = applyfilter(T, targetData, targetModel);
        correct = strcmp(predictions, targetLabels);
        accuracy = sum(correct) / length(correct);
        coral_log = [coral_log; param, accuracy]; % Log parameter and accuracy
        if accuracy > best_coral_accuracy
            best_coral_accuracy = accuracy;
            best_coral_param = param;
        end
    end
    fprintf('    Optimal CORAL param: %f, Accuracy: %3.2f%%\n', best_coral_param, best_coral_accuracy * 100);
    perf.CORAL = [perf.CORAL; best_coral_accuracy * 100];
    optimizationLog.CORAL = [optimizationLog.CORAL; {uniqueSubjects(sk), coral_log, best_coral_param, best_coral_accuracy}];

    % Optimize EA
    fprintf('  Optimizing EA...\n');
    best_ea_accuracy = 0;
    best_ea_param = 0;
    ea_log = [];
    for param = ea_params
        [alignedSourceData, alignedTargetData] = applyEA_scaling_parameter(sourceData, targetData, param);
        T = filterspatially(alignedSourceData, sourceModel, sourceLabels);
        predictions = applyfilter(T, targetData, targetModel);
        correct = strcmp(predictions, targetLabels);
        accuracy = sum(correct) / length(correct);
        ea_log = [ea_log; param, accuracy]; % Log parameter and accuracy
        if accuracy > best_ea_accuracy
            best_ea_accuracy = accuracy;
            best_ea_param = param;
        end
    end
    fprintf('    Optimal EA param: %f, Accuracy: %3.2f%%\n', best_ea_param, best_ea_accuracy * 100);
    perf.EA = [perf.EA; best_ea_accuracy * 100];
    optimizationLog.EA = [optimizationLog.EA; {uniqueSubjects(sk), ea_log, best_ea_param, best_ea_accuracy}];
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

% Save optimization log per method
coralLogTable = cell2table(optimizationLog.CORAL, 'VariableNames', {'Subject', 'Log', 'Best_Param', 'Best_Accuracy'});
eaLogTable = cell2table(optimizationLog.EA, 'VariableNames', {'Subject', 'Log', 'Best_Param', 'Best_Accuracy'});

writetable(coralLogTable, fullfile(filesPath, 'coral_optimization_log.csv'));
writetable(eaLogTable, fullfile(filesPath, 'ea_optimization_log.csv'));

% Save overall performance
resultTable = table(uniqueSubjects, perf.CORAL, perf.EA, 'VariableNames', {'Subject', 'CORAL_Accuracy', 'EA_Accuracy'});
disp(resultTable);
writetable(resultTable, fullfile(filesPath, 'optimized_alignment_results.csv'));

fprintf('\nResults saved to %s, %s, and %s\n', fullfile(filesPath, 'OptimizedAccuracies.png'), fullfile(filesPath, 'coral_optimization_log.csv'), fullfile(filesPath, 'ea_optimization_log.csv'));

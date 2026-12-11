%% ========================================================================
%  NASA C-MAPSS (FD001 - FD004) FULL PIPELINE & INTERACTIVE RUL APP
%  Project: Engine Health Monitoring & Predictive Maintenance
%  Environment: MATLAB R2026a
%
%  Save this file as: CMAPSS_AllSubsets_And_App.m
%  Place it INSIDE the 'Engine_Health_Predictive_Maintenance' folder
%  and click Run.
%% ========================================================================

function CMAPSS_AllSubsets_And_App()
    clc;
    close all;
    rng(42);

    fprintf('\n============================================================\n');
    fprintf(' NASA C-MAPSS (FD001 - FD004) END-TO-END PIPELINE & GUI\n');
    fprintf('============================================================\n');

    %% 1. SETUP DIRECTORIES (RUNS DIRECTLY INSIDE PROJECT FOLDER)
    scriptDir = fileparts(mfilename('fullpath'));
    if isempty(scriptDir)
        scriptDir = pwd;
    end
    [~, folderName] = fileparts(scriptDir);
    if strcmp(folderName, 'Engine_Health_Predictive_Maintenance')
        projectFolder = scriptDir;
    else
        projectFolder = fullfile(scriptDir, 'Engine_Health_Predictive_Maintenance');
    end

    rawFolder       = fullfile(projectFolder, 'data', 'raw');
    processedFolder = fullfile(projectFolder, 'data', 'processed');
    modelFolder     = fullfile(projectFolder, 'results', 'models');
    figuresFolder   = fullfile(projectFolder, 'results', 'figures');

    folders = {rawFolder, processedFolder, modelFolder, figuresFolder};
    for i = 1:numel(folders)
        if ~exist(folders{i}, 'dir')
            mkdir(folders{i});
        end
    end

    %% 2. VERIFY TOOLBOXES
    requiredFuncs = {'fitrensemble', 'fitrsvm', 'trainNetwork', 'lstmLayer', 'kmeans'};
    for i = 1:numel(requiredFuncs)
        if isempty(which(requiredFuncs{i}))
            error('Missing required MATLAB function/toolbox: %s', requiredFuncs{i});
        end
    end

    %% 3. DOWNLOAD ALL 4 SUBSETS (FD001 - FD004) WITH MIRROR FALLBACK
    subsets = {'FD001', 'FD002', 'FD003', 'FD004'};
    mirrorURLs = {
        'https://raw.githubusercontent.com/SumantMalekar/CMAPSSData/main/'
        'https://raw.githubusercontent.com/LahiruJayasinghe/RUL-Net/master/CMAPSSData/'
    };
    options = weboptions('Timeout', 120);

    fprintf('\n--- STEP 1: DOWNLOADING / VERIFYING DATASETS (FD001-FD004) ---\n');
    for s = 1:numel(subsets)
        sub = subsets{s};
        files = {
            sprintf('train_%s.txt', sub)
            sprintf('test_%s.txt', sub)
            sprintf('RUL_%s.txt', sub)
        };
        for f = 1:numel(files)
            outPath = fullfile(rawFolder, files{f});
            if isfile(outPath)
                info = dir(outPath);
                if ~isempty(info) && info.bytes > 0
                    fprintf('[CACHED]  %s (%.2f MB)\n', files{f}, info.bytes / (1024^2));
                    continue;
                end
            end

            downloaded = false;
            for m = 1:numel(mirrorURLs)
                fileURL = [mirrorURLs{m} files{f}];
                fprintf('[FETCH]   Downloading %s (Mirror %d)...\n', files{f}, m);
                try
                    websave(outPath, fileURL, options);
                    info = dir(outPath);
                    if ~isempty(info) && info.bytes > 0
                        fprintf('[SUCCESS] %s (%.2f MB)\n', files{f}, info.bytes / (1024^2));
                        downloaded = true;
                        break;
                    end
                catch
                    if isfile(outPath), delete(outPath); end
                end
            end

            if ~downloaded
                error('Could not download %s from any mirror. Check your internet connection.', files{f});
            end
        end
    end

    %% 4. RUN COMPLETE TRAINING & EVALUATION ACROSS FD001 - FD004
    allSummaryRows = table();

    for s = 1:numel(subsets)
        sub = subsets{s};
        fprintf('\n============================================================\n');
        fprintf(' PROCESSING SUBSET: %s (%d of %d)\n', sub, s, numel(subsets));
        fprintf('============================================================\n');

        subSummary = processAndTrainSubset(sub, rawFolder, processedFolder, modelFolder, figuresFolder);
        allSummaryRows = [allSummaryRows; subSummary]; %#ok<AGROW>
    end

    %% 5. SAVE & DISPLAY OVERALL BENCHMARK TABLE
    overallFile = fullfile(processedFolder, 'overall_FD001_to_FD004_summary.csv');
    writetable(allSummaryRows, overallFile);

    fprintf('\n============================================================\n');
    fprintf(' FINAL BENCHMARK RESULTS ACROSS ALL FOUR SUBSETS\n');
    fprintf('============================================================\n');
    disp(allSummaryRows);
    fprintf('Saved overall benchmark table to:\n  %s\n', overallFile);

    %% 6. GENERATE COMBINED 4-SUBSET COMPARISON CHART
    plotOverallComparison(allSummaryRows, figuresFolder);

    %% 7. LAUNCH INTERACTIVE RUL PREDICTIVE MAINTENANCE APP
    fprintf('\nLaunching Interactive RUL Predictive Maintenance Tool...\n');
    launchPredictiveMaintenanceGUI(projectFolder);
end

%% ========================================================================
%  CORE PIPELINE FUNCTION FOR ONE SUBSET (FD001 - FD004)
%% ========================================================================
function summaryTable = processAndTrainSubset(subsetName, rawFolder, processedFolder, modelFolder, figuresFolder)
    rng(42);
    RUL_CAP        = 125;
    windowSize     = 10;
    sequenceLength = 30;

    trainRaw    = readmatrix(fullfile(rawFolder, sprintf('train_%s.txt', subsetName)));
    testRaw     = readmatrix(fullfile(rawFolder, sprintf('test_%s.txt', subsetName)));
    officialRUL = readmatrix(fullfile(rawFolder, sprintf('RUL_%s.txt', subsetName)));
    officialRUL = officialRUL(:);

    trainRaw = trainRaw(:, 1:26);
    testRaw  = testRaw(:, 1:26);

    trainEngineIDs = unique(trainRaw(:, 1), 'sorted');
    trainRUL = zeros(size(trainRaw, 1), 1);
    for i = 1:numel(trainEngineIDs)
        rows = (trainRaw(:, 1) == trainEngineIDs(i));
        maxCyc = max(trainRaw(rows, 2));
        trainRUL(rows) = min(maxCyc - trainRaw(rows, 2), RUL_CAP);
    end

    %% STEP A: OPERATING-REGIME NORMALIZATION (CRITICAL FOR FD002 & FD004)
    isMultiRegime = ismember(subsetName, {'FD002', 'FD004'});
    if isMultiRegime
        numRegimes = 6;
        fprintf('[%s] Multi-regime dataset detected -> Applying 6-cluster K-Means regime normalization.\n', subsetName);
        [trainRegime, regimeCentroids] = kmeans(trainRaw(:, 3:5), numRegimes, ...
            'Replicates', 5, 'MaxIter', 300);
        distMat = pdist2(testRaw(:, 3:5), regimeCentroids);
        [~, testRegime] = min(distMat, [], 2);
    else
        numRegimes = 1;
        regimeCentroids = mean(trainRaw(:, 3:5), 1);
        trainRegime = ones(size(trainRaw, 1), 1);
        testRegime  = ones(size(testRaw, 1), 1);
    end

    regimeMeans = zeros(numRegimes, 21);
    regimeStds  = ones(numRegimes, 21);
    trainSensorsNorm = zeros(size(trainRaw, 1), 21);
    testSensorsNorm  = zeros(size(testRaw, 1), 21);

    for r = 1:numRegimes
        trMask = (trainRegime == r);
        teMask = (testRegime == r);
        mu  = mean(trainRaw(trMask, 6:26), 1);
        sig = std(trainRaw(trMask, 6:26), 0, 1);
        sig(sig < 1e-6) = 1;

        regimeMeans(r, :) = mu;
        regimeStds(r, :)  = sig;

        trainSensorsNorm(trMask, :) = (trainRaw(trMask, 6:26) - mu) ./ sig;
        if any(teMask)
            testSensorsNorm(teMask, :) = (testRaw(teMask, 6:26) - mu) ./ sig;
        end
    end

    %% STEP B: DYNAMIC SENSOR SELECTION VIA CORRELATION WITH RUL
    corrs = zeros(21, 1);
    for s = 1:21
        col = trainSensorsNorm(:, s);
        if std(col) > 1e-6
            cMat = corrcoef(col, trainRUL);
            corrs(s) = abs(cMat(1, 2));
        else
            corrs(s) = 0;
        end
    end
    [~, rankIdx] = sort(corrs, 'descend');
    selectedSensors = sort(rankIdx(1:8))';
    fprintf('[%s] Selected top %d sensors: %s\n', subsetName, numel(selectedSensors), mat2str(selectedSensors));

    %% STEP C: TIME-SERIES FEATURE ENGINEERING (TRAIN & TEST)
    [XTrainAll, featureNames] = buildTimeSeriesFeatures(trainRaw(:, 1:2), trainSensorsNorm, selectedSensors, windowSize);
    [XTestAll, ~]             = buildTimeSeriesFeatures(testRaw(:, 1:2),  testSensorsNorm,  selectedSensors, windowSize);
    numFeatures = numel(featureNames);

    %% STEP D: ENGINE-WISE 80/20 SPLIT FOR VALIDATION
    numTrainEngines = numel(trainEngineIDs);
    shuffledIDs     = trainEngineIDs(randperm(numTrainEngines));
    splitIdx        = floor(0.8 * numTrainEngines);
    trIDs           = shuffledIDs(1:splitIdx);
    valIDs          = shuffledIDs(splitIdx+1:end);

    trMask  = ismember(trainRaw(:, 1), trIDs);
    valMask = ismember(trainRaw(:, 1), valIDs);

    XTr  = XTrainAll(trMask, :);
    YTr  = trainRUL(trMask);
    XVal = XTrainAll(valMask, :);
    YVal = trainRUL(valMask);

    %% STEP E: TRAIN MODEL 1 - RANDOM FOREST
    fprintf('[%s] Training Random Forest (100 trees)...\n', subsetName);
    treeTemplate = templateTree('MinLeafSize', 5);
    rfModel = fitrensemble(XTr, YTr, 'Method', 'Bag', 'NumLearningCycles', 100, 'Learners', treeTemplate);

    %% STEP F: TRAIN MODEL 2 - SUPPORT VECTOR REGRESSION (RBF)
    fprintf('[%s] Training Gaussian SVR...\n', subsetName);
    if size(XTr, 1) > 25000
        subIdx = randperm(size(XTr, 1), 25000);
        svrModel = fitrsvm(XTr(subIdx, :), YTr(subIdx), 'KernelFunction', 'gaussian', ...
            'KernelScale', 'auto', 'BoxConstraint', 10, 'Epsilon', 5, 'Standardize', true);
    else
        svrModel = fitrsvm(XTr, YTr, 'KernelFunction', 'gaussian', ...
            'KernelScale', 'auto', 'BoxConstraint', 10, 'Epsilon', 5, 'Standardize', true);
    end

    %% STEP G: TRAIN MODEL 3 - LSTM DEEP LEARNING MODEL
    fprintf('[%s] Training LSTM Network...\n', subsetName);
    featMean = mean(XTr, 1);
    featStd  = std(XTr, 0, 1);
    featStd(featStd < 1e-8) = 1;
    XTrainNormAll = (XTrainAll - featMean) ./ featStd;

    [XSeqTr, YSeqTr]   = buildSequences(XTrainNormAll, trainRUL, trainRaw(:, 1), trainRaw(:, 2), trIDs, sequenceLength);
    [XSeqVal, YSeqVal] = buildSequences(XTrainNormAll, trainRUL, trainRaw(:, 1), trainRaw(:, 2), valIDs, sequenceLength);

    layers = [
        sequenceInputLayer(numFeatures, 'Normalization', 'none')
        lstmLayer(100, 'OutputMode', 'last')
        dropoutLayer(0.2)
        fullyConnectedLayer(50)
        reluLayer
        fullyConnectedLayer(1)
        regressionLayer
    ];

    lstmOpts = trainingOptions('adam', ...
        'MaxEpochs', 25, ...
        'MiniBatchSize', 128, ...
        'InitialLearnRate', 0.001, ...
        'GradientThreshold', 1, ...
        'Shuffle', 'every-epoch', ...
        'ValidationData', {XSeqVal, YSeqVal}, ...
        'ValidationFrequency', 100, ...
        'Verbose', false);

    lstmModel = trainNetwork(XSeqTr, YSeqTr, layers, lstmOpts);

    %% STEP H: EVALUATE ON OFFICIAL UNSEEN TEST SET
    testEngineIDs  = unique(testRaw(:, 1), 'sorted');
    numTestEngines = numel(testEngineIDs);

    XTestFinal    = zeros(numTestEngines, numFeatures);
    XTestNormAll  = (XTestAll - featMean) ./ featStd;
    testSequences = cell(numTestEngines, 1);

    for e = 1:numTestEngines
        eRows = find(testRaw(:, 1) == testEngineIDs(e));
        [~, ord] = sort(testRaw(eRows, 2));
        eRows = eRows(ord);

        XTestFinal(e, :) = XTestAll(eRows(end), :);

        seq = XTestNormAll(eRows, :);
        if size(seq, 1) < sequenceLength
            padCount = sequenceLength - size(seq, 1);
            seq = [repmat(seq(1, :), padCount, 1); seq]; %#ok<AGROW>
        else
            seq = seq(end-sequenceLength+1:end, :);
        end
        testSequences{e} = seq';
    end

    rfPred   = clampRUL(predict(rfModel, XTestFinal), RUL_CAP);
    svrPred  = clampRUL(predict(svrModel, XTestFinal), RUL_CAP);
    lstmPred = clampRUL(predict(lstmModel, testSequences, 'MiniBatchSize', 128), RUL_CAP);

    [rfMAE, rfRMSE, rfR2, rfNASA]         = evaluateMetrics(officialRUL, rfPred);
    [svrMAE, svrRMSE, svrR2, svrNASA]     = evaluateMetrics(officialRUL, svrPred);
    [lstmMAE, lstmRMSE, lstmR2, lstmNASA] = evaluateMetrics(officialRUL, lstmPred);

    %% STEP I: SAVE SUBSET ARTIFACTS & MODELS
    predTable = table(testEngineIDs, officialRUL, rfPred, svrPred, lstmPred, ...
        'VariableNames', {'EngineID', 'ActualRUL', 'RandomForestRUL', 'SVRRUL', 'LSTMRUL'});
    writetable(predTable, fullfile(processedFolder, sprintf('%s_official_test_predictions.csv', subsetName)));

    save(fullfile(modelFolder, sprintf('%s_bundle.mat', subsetName)), ...
        'subsetName', 'rfModel', 'svrModel', 'lstmModel', ...
        'selectedSensors', 'featureNames', 'windowSize', 'sequenceLength', ...
        'isMultiRegime', 'regimeCentroids', 'regimeMeans', 'regimeStds', ...
        'featMean', 'featStd', 'RUL_CAP');

    fig = figure('Visible', 'off', 'Name', sprintf('%s Test Comparison', subsetName));
    tiledlayout(1, 3, 'TileSpacing', 'compact');
    preds = {rfPred, svrPred, lstmPred};
    titles = {
        sprintf('RF (RMSE=%.1f)', rfRMSE)
        sprintf('SVR (RMSE=%.1f)', svrRMSE)
        sprintf('LSTM (RMSE=%.1f)', lstmRMSE)
    };
    for k = 1:3
        nexttile;
        scatter(officialRUL, preds{k}, 20, 'filled');
        hold on;
        plot([0 150], [0 150], 'k--', 'LineWidth', 1.2);
        xlim([0 150]); ylim([0 150]);
        xlabel('Actual RUL'); ylabel('Predicted RUL');
        title(titles{k}); grid on;
    end
    sgtitle(sprintf('NASA C-MAPSS %s - Official Test Predictions', subsetName));
    saveas(fig, fullfile(figuresFolder, sprintf('%s_actual_vs_predicted.png', subsetName)));
    close(fig);

    summaryTable = table( ...
        repmat(string(subsetName), 3, 1), ...
        ["Random Forest"; "SVR"; "LSTM"], ...
        [rfMAE; svrMAE; lstmMAE], ...
        [rfRMSE; svrRMSE; lstmRMSE], ...
        [rfR2; svrR2; lstmR2], ...
        [rfNASA; svrNASA; lstmNASA], ...
        'VariableNames', {'Subset', 'Model', 'MAE', 'RMSE', 'R2', 'NASA_Score'});

    disp(summaryTable);
end

%% ========================================================================
%  HELPER: TIME-SERIES FEATURE EXTRACTION
%% ========================================================================
function [featureMatrix, featureNames] = buildTimeSeriesFeatures(idCycleMat, sensorsNorm, selectedSensors, windowSize)
    numRows = size(idCycleMat, 1);
    numSens = numel(selectedSensors);
    featureMatrix = zeros(numRows, numSens * 4);
    featureNames  = cell(1, numSens * 4);

    for s = 1:numSens
        sNum = selectedSensors(s);
        baseIdx = (s - 1) * 4;
        featureNames{baseIdx + 1} = sprintf('Sensor%d_Raw', sNum);
        featureNames{baseIdx + 2} = sprintf('Sensor%d_RollingMean', sNum);
        featureNames{baseIdx + 3} = sprintf('Sensor%d_RollingStd', sNum);
        featureNames{baseIdx + 4} = sprintf('Sensor%d_Difference', sNum);
    end

    engineIDs = unique(idCycleMat(:, 1));
    for e = 1:numel(engineIDs)
        rows = find(idCycleMat(:, 1) == engineIDs(e));
        [~, ord] = sort(idCycleMat(rows, 2));
        rows = rows(ord);

        for s = 1:numSens
            sNum = selectedSensors(s);
            vals = sensorsNorm(rows, sNum);

            rMean = movmean(vals, [windowSize - 1, 0]);
            rStd  = movstd(vals,  [windowSize - 1, 0]);
            rDiff = [0; diff(vals)];

            baseIdx = (s - 1) * 4;
            featureMatrix(rows, baseIdx + 1) = vals;
            featureMatrix(rows, baseIdx + 2) = rMean;
            featureMatrix(rows, baseIdx + 3) = rStd;
            featureMatrix(rows, baseIdx + 4) = rDiff;
        end
    end
end

%% ========================================================================
%  HELPER: SLIDING WINDOW SEQUENCE BUILDER FOR LSTM
%% ========================================================================
function [sequences, targets] = buildSequences(XNorm, Y, engineIDs, cycles, targetEngineIDs, seqLen)
    sequences = {};
    targets   = [];
    for e = 1:numel(targetEngineIDs)
        rows = find(engineIDs == targetEngineIDs(e));
        [~, ord] = sort(cycles(rows));
        rows = rows(ord);
        nCyc = numel(rows);
        if nCyc < seqLen
            padCount = seqLen - nCyc;
            seq = [repmat(XNorm(rows(1), :), padCount, 1); XNorm(rows, :)];
            sequences{end+1, 1} = seq'; %#ok<AGROW>
            targets(end+1, 1)   = Y(rows(end)); %#ok<AGROW>
        else
            for k = seqLen:nCyc
                winRows = rows(k-seqLen+1:k);
                sequences{end+1, 1} = XNorm(winRows, :)'; %#ok<AGROW>
                targets(end+1, 1)   = Y(rows(k)); %#ok<AGROW>
            end
        end
    end
end

%% ========================================================================
%  HELPER: EVALUATION METRICS & CLAMPING
%% ========================================================================
function pred = clampRUL(pred, cap)
    pred = max(0, min(cap, pred(:)));
end

function [MAE, RMSE, R2, NASA_Score] = evaluateMetrics(actual, predicted)
    actual    = actual(:);
    predicted = predicted(:);
    errors    = predicted - actual;
    MAE       = mean(abs(errors));
    RMSE      = sqrt(mean(errors .^ 2));
    R2        = 1 - sum(errors .^ 2) / sum((actual - mean(actual)) .^ 2);

    scoreTerms = zeros(size(errors));
    under = errors < 0;
    scoreTerms(under)  = exp(min(-errors(under) / 13, 700)) - 1;
    scoreTerms(~under) = exp(min(errors(~under) / 10, 700)) - 1;
    NASA_Score = sum(scoreTerms);
end

%% ========================================================================
%  HELPER: COMBINED 4-SUBSET RMSE BAR CHART
%% ========================================================================
function plotOverallComparison(summaryTable, figuresFolder)
    subsets = ["FD001", "FD002", "FD003", "FD004"];
    models  = ["Random Forest", "SVR", "LSTM"];
    rmseMat = zeros(4, 3);
    for i = 1:4
        for j = 1:3
            idx = (summaryTable.Subset == subsets(i)) & (summaryTable.Model == models(j));
            if any(idx)
                rmseMat(i, j) = summaryTable.RMSE(idx);
            end
        end
    end
    fig = figure('Visible', 'off', 'Name', 'Overall RMSE Comparison');
    bar(rmseMat);
    set(gca, 'XTickLabel', cellstr(subsets));
    ylabel('Test RMSE (cycles)');
    title('NASA C-MAPSS (FD001 - FD004) Model RMSE Comparison');
    legend(cellstr(models), 'Location', 'northwest');
    grid on;
    saveas(fig, fullfile(figuresFolder, 'overall_FD001_to_FD004_RMSE.png'));
    close(fig);
end

%% ========================================================================
%  GAP 2: INTERACTIVE PREDICTIVE MAINTENANCE GUI APPLICATION
%  Can be called standalone anytime via: launchPredictiveMaintenanceGUI()
%% ========================================================================
function launchPredictiveMaintenanceGUI(projectFolder)
    if nargin < 1 || isempty(projectFolder)
        scriptDir = fileparts(mfilename('fullpath'));
        if isempty(scriptDir), scriptDir = pwd; end
        [~, folderName] = fileparts(scriptDir);
        if strcmp(folderName, 'Engine_Health_Predictive_Maintenance')
            projectFolder = scriptDir;
        else
            projectFolder = fullfile(scriptDir, 'Engine_Health_Predictive_Maintenance');
        end
    end

    rawFolder   = fullfile(projectFolder, 'data', 'raw');
    modelFolder = fullfile(projectFolder, 'results', 'models');

    state.projectFolder = projectFolder;
    state.rawFolder     = rawFolder;
    state.modelFolder   = modelFolder;
    state.testData      = [];
    state.actualRUL     = [];
    state.bundle        = [];

    %% CREATE MAIN UI FIGURE
    fig = uifigure('Name', 'Turbofan Engine RUL Predictive Maintenance Tool', ...
        'Position', [120, 100, 1050, 640], 'Color', [0.96 0.97 0.98]);

    mainGrid = uigridlayout(fig, [1, 2]);
    mainGrid.ColumnWidth = {310, '1x'};
    mainGrid.Padding = [12 12 12 12];
    mainGrid.ColumnSpacing = 12;

    %% LEFT CONTROL PANEL
    ctrlPanel = uipanel(mainGrid, 'Title', 'Diagnostics & Controls', ...
        'FontWeight', 'bold', 'FontSize', 13, 'BackgroundColor', [1 1 1]);
    ctrlGrid = uigridlayout(ctrlPanel, [11, 1]);
    ctrlGrid.RowHeight = {34, 24, 32, 24, 32, 24, 32, 24, 42, 70, '1x'};
    ctrlGrid.RowSpacing = 6;

    btnLoad = uibutton(ctrlGrid, 'Text', 'Load Sensor CSV / TXT...', ...
        'FontWeight', 'bold', 'BackgroundColor', [0.16 0.45 0.78], 'FontColor', [1 1 1]);

    uilabel(ctrlGrid, 'Text', 'Dataset Subset (Model Bundle):', 'FontWeight', 'bold');
    ddSubset = uidropdown(ctrlGrid, 'Items', {'FD001', 'FD002', 'FD003', 'FD004'}, 'Value', 'FD001');

    uilabel(ctrlGrid, 'Text', 'Predictive Model:', 'FontWeight', 'bold');
    ddModel = uidropdown(ctrlGrid, 'Items', {'LSTM', 'Random Forest', 'SVR'}, 'Value', 'LSTM');

    uilabel(ctrlGrid, 'Text', 'Select Engine ID:', 'FontWeight', 'bold');
    ddEngine = uidropdown(ctrlGrid, 'Items', {'1'}, 'Value', '1');

    lblThresh = uilabel(ctrlGrid, 'Text', 'Health Warning Threshold: 30 cycles', 'FontWeight', 'bold');
    sldThresh = uislider(ctrlGrid, 'Limits', [5 80], 'Value', 30);

    statusPanel = uipanel(ctrlGrid, 'Title', 'Current Engine Health Status', ...
        'FontWeight', 'bold', 'BackgroundColor', [0.97 0.98 0.99]);
    statusGrid = uigridlayout(statusPanel, [1, 2]);
    statusGrid.ColumnWidth = {32, '1x'};
    lamp = uilamp(statusGrid, 'Color', [0.2 0.75 0.3]);
    lblStatus = uilabel(statusGrid, 'Text', 'READY - Select Engine', 'FontWeight', 'bold', 'FontSize', 12);

    txtSummary = uitextarea(ctrlGrid, 'Editable', 'off', 'FontSize', 12, ...
        'Value', {'Load a test dataset or select a subset to view cycle-by-cycle RUL predictions.'});

    %% RIGHT VISUALIZATION PANEL
    plotPanel = uipanel(mainGrid, 'Title', 'Remaining Useful Life (RUL) Trajectory & Degradation Forecast', ...
        'FontWeight', 'bold', 'FontSize', 13, 'BackgroundColor', [1 1 1]);
    plotGrid = uigridlayout(plotPanel, [1, 1]);
    ax = uiaxes(plotGrid);
    ax.FontSize = 11;
    grid(ax, 'on');
    xlabel(ax, 'Operating Cycle');
    ylabel(ax, 'Remaining Useful Life (Cycles)');
    title(ax, 'Predicted vs. Ground-Truth RUL Trajectory');

    %% CALLBACKS
    btnLoad.ButtonPushedFcn = @(~, ~) onLoadCustomFile();
    ddSubset.ValueChangedFcn = @(~, ~) onSubsetChanged();
    ddModel.ValueChangedFcn  = @(~, ~) updateEngineForecast();
    ddEngine.ValueChangedFcn = @(~, ~) updateEngineForecast();
    sldThresh.ValueChangedFcn = @(src, ~) onThresholdChanged(src.Value);

    onSubsetChanged();

    function onThresholdChanged(val)
        lblThresh.Text = sprintf('Health Warning Threshold: %d cycles', round(val));
        updateEngineForecast();
    end

    function onLoadCustomFile()
        [file, path] = uigetfile({'*.txt;*.csv', 'Sensor Telemetry Files (*.txt, *.csv)'}, ...
            'Select C-MAPSS Test File or Sensor CSV', rawFolder);
        if isequal(file, 0)
            return;
        end
        fullPath = fullfile(path, file);
        raw = readmatrix(fullPath);
        if size(raw, 2) < 26
            uialert(fig, 'File must have at least 26 columns (EngineID, Cycle, 3 Settings, 21 Sensors).', 'Invalid Format');
            return;
        end
        state.testData = raw(:, 1:26);
        state.actualRUL = [];

        rulCandidate = fullfile(path, strrep(file, 'test_', 'RUL_'));
        if ~strcmp(rulCandidate, fullPath) && isfile(rulCandidate)
            state.actualRUL = readmatrix(rulCandidate);
        end

        eIDs = unique(state.testData(:, 1), 'sorted');
        ddEngine.Items = cellstr(string(eIDs));
        ddEngine.Value = ddEngine.Items{1};
        updateEngineForecast();
    end

    function onSubsetChanged()
        sub = ddSubset.Value;
        bundlePath = fullfile(state.modelFolder, sprintf('%s_bundle.mat', sub));
        if ~isfile(bundlePath)
            lblStatus.Text = sprintf('Model bundle for %s not found.', sub);
            lamp.Color = [0.85 0.2 0.2];
            return;
        end
        state.bundle = load(bundlePath);

        defaultTest = fullfile(state.rawFolder, sprintf('test_%s.txt', sub));
        defaultRUL  = fullfile(state.rawFolder, sprintf('RUL_%s.txt', sub));
        if isfile(defaultTest)
            raw = readmatrix(defaultTest);
            state.testData = raw(:, 1:26);
            if isfile(defaultRUL)
                state.actualRUL = readmatrix(defaultRUL);
            else
                state.actualRUL = [];
            end
            eIDs = unique(state.testData(:, 1), 'sorted');
            ddEngine.Items = cellstr(string(eIDs));
            ddEngine.Value = ddEngine.Items{1};
            updateEngineForecast();
        end
    end

    function updateEngineForecast()
        if isempty(state.bundle) || isempty(state.testData)
            return;
        end

        b = state.bundle;
        selEngine = str2double(ddEngine.Value);
        modelType = ddModel.Value;
        threshold = round(sldThresh.Value);

        eRows = find(state.testData(:, 1) == selEngine);
        if isempty(eRows), return; end
        [~, ord] = sort(state.testData(eRows, 2));
        eRows = eRows(ord);
        engRaw = state.testData(eRows, :);
        cycles = engRaw(:, 2);
        nCyc   = numel(cycles);

        % 1. Regime Normalization
        if b.isMultiRegime
            distMat = pdist2(engRaw(:, 3:5), b.regimeCentroids);
            [~, reg] = min(distMat, [], 2);
        else
            reg = ones(nCyc, 1);
        end

        sensNorm = zeros(nCyc, 21);
        for r = 1:size(b.regimeMeans, 1)
            mask = (reg == r);
            if any(mask)
                sensNorm(mask, :) = (engRaw(mask, 6:26) - b.regimeMeans(r, :)) ./ b.regimeStds(r, :);
            end
        end

        % 2. Feature Extraction
        [XEng, ~] = buildTimeSeriesFeatures(engRaw(:, 1:2), sensNorm, b.selectedSensors, b.windowSize);

        % 3. Cycle-by-Cycle RUL Inference
        predCurve = zeros(nCyc, 1);
        switch modelType
            case 'Random Forest'
                predCurve = clampRUL(predict(b.rfModel, XEng), b.RUL_CAP);
            case 'SVR'
                predCurve = clampRUL(predict(b.svrModel, XEng), b.RUL_CAP);
            case 'LSTM'
                XEngNorm = (XEng - b.featMean) ./ b.featStd;
                seqCell = cell(nCyc, 1);
                for k = 1:nCyc
                    if k < b.sequenceLength
                        padCount = b.sequenceLength - k;
                        seq = [repmat(XEngNorm(1, :), padCount, 1); XEngNorm(1:k, :)];
                    else
                        seq = XEngNorm(k-b.sequenceLength+1:k, :);
                    end
                    seqCell{k} = seq';
                end
                predCurve = clampRUL(predict(b.lstmModel, seqCell, 'MiniBatchSize', 128), b.RUL_CAP);
        end

        finalPredRUL = predCurve(end);

        % 4. Update Status Lamp & Text Summary
        if finalPredRUL <= threshold
            lamp.Color = [0.88 0.18 0.18];
            statusStr  = 'CRITICAL: MAINTENANCE REQUIRED';
        elseif finalPredRUL <= threshold * 1.6
            lamp.Color = [0.95 0.65 0.10];
            statusStr  = 'WARNING: SCHEDULE INSPECTION';
        else
            lamp.Color = [0.15 0.72 0.30];
            statusStr  = 'HEALTHY: NORMAL OPERATION';
        end
        lblStatus.Text = statusStr;

        summaryLines = {
            sprintf('Subset / Model : %s | %s', b.subsetName, modelType)
            sprintf('Engine ID      : %d (%d cycles logged)', selEngine, nCyc)
            sprintf('Predicted RUL  : %.1f cycles', finalPredRUL)
        };

        hasActual = false;
        trueFinalRUL = NaN;
        if ~isempty(state.actualRUL)
            allIDs = unique(state.testData(:, 1), 'sorted');
            idx = find(allIDs == selEngine, 1);
            if ~isempty(idx) && idx <= numel(state.actualRUL)
                hasActual = true;
                trueFinalRUL = state.actualRUL(idx);
                err = finalPredRUL - trueFinalRUL;
                summaryLines{end+1} = sprintf('Actual RUL     : %.1f cycles', trueFinalRUL);
                summaryLines{end+1} = sprintf('Error (Pred-Act): %+.1f cycles', err);
            end
        end
        txtSummary.Value = summaryLines;

        % 5. Plot Trajectory & Warning Threshold
        cla(ax);
        hold(ax, 'on');
        plot(ax, cycles, predCurve, '-o', 'LineWidth', 2, 'MarkerSize', 4, ...
            'Color', [0.12 0.45 0.80], 'DisplayName', sprintf('%s Predicted RUL', modelType));

        if hasActual
            trueCurve = min(trueFinalRUL + (cycles(end) - cycles), b.RUL_CAP);
            plot(ax, cycles, trueCurve, '--', 'LineWidth', 1.8, ...
                'Color', [0.15 0.65 0.35], 'DisplayName', 'True RUL (Capped @ 125)');
        end

        yline(ax, threshold, 'r-.', 'LineWidth', 1.8, ...
            'DisplayName', sprintf('Warning Threshold (%d cyc)', threshold));

        ylim(ax, [0, b.RUL_CAP + 10]);
        xlim(ax, [1, max(2, cycles(end))]);
        xlabel(ax, 'Operating Cycle');
        ylabel(ax, 'Remaining Useful Life (Cycles)');
        title(ax, sprintf('%s - Engine #%d RUL Forecast (%s)', b.subsetName, selEngine, modelType));
        legend(ax, 'Location', 'best');
        grid(ax, 'on');
        hold(ax, 'off');
    end
end
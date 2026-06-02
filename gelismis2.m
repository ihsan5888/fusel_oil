% ---------------------------------------------------------
% Data Preparation
% ---------------------------------------------------------
numFeatures = 2;  
numSamples = 60;  

% Split data into inputs and output
X_data_raw = data(:, 1:2);  % Inputs [60 x 2]
Y_data_raw = data(:, 3);    % Output (NOx conversion ratio) [60 x 1]

% Save mean and std for Monte Carlo and further steps
X_mean = mean(X_data_raw);
X_std = std(X_data_raw);

% Normalize input data
X_data = (X_data_raw - X_mean) ./ X_std;  

% Normalize output (NOx conversion ratio)
Y_mean = mean(Y_data_raw);
Y_std = std(Y_data_raw);
Y_data = (Y_data_raw - Y_mean) / Y_std;

% Convert input data into cell array for sequence-to-one LSTM
X = num2cell(X_data, 2);  
Y = Y_data;  

% Define the objective function for Bayesian optimization (CNN-LSTM)
objectiveFcn = @(params) evaluateModel(X, Y, params, Y_mean, Y_std);

% Define hyperparameters to optimize for CNN-LSTM
optimVars = [
    optimizableVariable('initialLearnRate', [1e-4, 1e-3], 'Transform', 'log') 
    optimizableVariable('numLSTMUnits', [10, 100], 'Type', 'integer')        
    optimizableVariable('numConvFilters', [8, 64], 'Type', 'integer')       
    optimizableVariable('dropoutRate', [0.1, 0.4])                         
    optimizableVariable('miniBatchSize', [4, 32], 'Type', 'integer')       
];

% Run Bayesian optimization for CNN-LSTM
disp('=== Optimizing Main Model (CNN-LSTM) ===');
bayesResults = bayesopt(objectiveFcn, optimVars, ...
    'MaxObjectiveEvaluations', 60, ... 
    'Verbose', 1, ...
    'UseParallel', false, ... 
    'AcquisitionFunctionName', 'expected-improvement-plus');

% Get the best hyperparameters
bestParams = bestPoint(bayesResults);
rng(42);

% Define 5-fold cross-validation
k = 5;
cv = cvpartition(numSamples, 'KFold', k);

% Initialize arrays to store metrics and ALL predictions for Taylor Diagram & Boxplot
rmse_folds = zeros(k, 1); r2_folds = zeros(k, 1); mae_folds = zeros(k, 1);
Y_pred_all = []; Y_test_all = [];

% Benchmark Metrics & Prediction Storage
rmse_svm = zeros(k, 1); r2_svm = zeros(k, 1); mae_svm = zeros(k, 1);
rmse_mlp = zeros(k, 1); r2_mlp = zeros(k, 1); mae_mlp = zeros(k, 1);
Y_pred_svm_all = []; 
Y_pred_mlp_all = []; 

disp('=== Starting 5-Fold Cross Validation with Bayesian Benchmarks ===');
% Perform k-fold cross-validation
for i = 1:k
    fprintf('\nProcessing Fold %d of %d...\n', i, k);
    trainIdx = cv.training(i);
    testIdx = cv.test(i);
    
    X_train = X(trainIdx);
    Y_train = Y(trainIdx);
    X_test = X(testIdx);
    Y_test = Y(testIdx);
    
    % Data format for SVM/MLP (Matrix format)
    X_train_mat = X_data(trainIdx, :);
    Y_train_mat = Y_data(trainIdx);
    X_test_mat = X_data(testIdx, :);
    Y_test_mat = Y_data(testIdx);
    
    % =====================================================
    % 1. CNN-LSTM (Optimized)
    % =====================================================
    layers = [
        sequenceInputLayer(1)
        lstmLayer(bestParams.numLSTMUnits, "OutputMode", "sequence")
        convolution1dLayer(3, bestParams.numConvFilters, 'Padding', 'same')
        batchNormalizationLayer
        reluLayer
        convolution1dLayer(3, bestParams.numConvFilters, 'Padding', 'same', 'DilationFactor', 2)
        batchNormalizationLayer
        reluLayer
        dropoutLayer(bestParams.dropoutRate)
        globalAveragePooling1dLayer
        fullyConnectedLayer(1)
        regressionLayer];
    
    options = trainingOptions('adam', ...
        'InitialLearnRate', bestParams.initialLearnRate, ...
        'MaxEpochs', 500, ...
        'MiniBatchSize', bestParams.miniBatchSize, ...
        'Shuffle', 'every-epoch', ...
        'Verbose', 0, ...
        'Plots', 'none'); 
    
    net = trainNetwork(X_train, Y_train, layers, options);
    Y_pred = predict(net, X_test);
    
    Y_pred_denorm = double(Y_pred) * Y_std + Y_mean; 
    Y_test_denorm = Y_test * Y_std + Y_mean;
    
    Y_pred_all = [Y_pred_all; Y_pred_denorm];
    Y_test_all = [Y_test_all; Y_test_denorm];
    
    rmse_folds(i) = sqrt(mean((Y_pred_denorm - Y_test_denorm).^2));
    mae_folds(i) = mean(abs(Y_pred_denorm - Y_test_denorm));
    ss_tot = sum((Y_test_denorm - mean(Y_test_denorm)).^2);
    r2_folds(i) = 1 - sum((Y_test_denorm - Y_pred_denorm).^2) / ss_tot;

    % =====================================================
    % 2. SVM with Bayesian Optimization
    % =====================================================
    mdl_svm = fitrsvm(X_train_mat, Y_train_mat, ...
        'OptimizeHyperparameters', 'auto', ...
        'HyperparameterOptimizationOptions', struct('AcquisitionFunctionName', 'expected-improvement-plus', ...
        'MaxObjectiveEvaluations', 25, 'ShowPlots', false, 'Verbose', 0));
    
    pred_svm = predict(mdl_svm, X_test_mat);
    pred_svm_denorm = double(pred_svm) * Y_std + Y_mean;
    Y_pred_svm_all = [Y_pred_svm_all; pred_svm_denorm]; 
    
    rmse_svm(i) = sqrt(mean((pred_svm_denorm - Y_test_denorm).^2));
    mae_svm(i) = mean(abs(pred_svm_denorm - Y_test_denorm));
    r2_svm(i) = 1 - sum((Y_test_denorm - pred_svm_denorm).^2) / ss_tot;

    % =====================================================
    % 3. MLP with Bayesian Optimization
    % =====================================================
    mdl_mlp = fitrnet(X_train_mat, Y_train_mat, ...
        'OptimizeHyperparameters', 'auto', ...
        'HyperparameterOptimizationOptions', struct('AcquisitionFunctionName', 'expected-improvement-plus', ...
        'MaxObjectiveEvaluations', 25, 'ShowPlots', false, 'Verbose', 0));
    
    pred_mlp = predict(mdl_mlp, X_test_mat);
    pred_mlp_denorm = double(pred_mlp) * Y_std + Y_mean;
    Y_pred_mlp_all = [Y_pred_mlp_all; pred_mlp_denorm]; 
    
    rmse_mlp(i) = sqrt(mean((pred_mlp_denorm - Y_test_denorm).^2));
    mae_mlp(i) = mean(abs(pred_mlp_denorm - Y_test_denorm));
    r2_mlp(i) = 1 - sum((Y_test_denorm - pred_mlp_denorm).^2) / ss_tot;
end

% Averages for Original Model
mean_rmse = mean(rmse_folds);
mean_r2 = mean(r2_folds);
mean_mae = mean(mae_folds);

% Averages for Benchmark Models
mean_rmse_svm = mean(rmse_svm); mean_r2_svm = mean(r2_svm); mean_mae_svm = mean(mae_svm);
mean_rmse_mlp = mean(rmse_mlp); mean_r2_mlp = mean(r2_mlp); mean_mae_mlp = mean(mae_mlp);

disp(' ');
disp('=== 5-Fold CV Benchmark Results (All Optimized) ===');
disp(['CNN-LSTM (Main) - R²: ', num2str(mean_r2), ' | RMSE: ', num2str(mean_rmse), ' | MAE: ', num2str(mean_mae)]);
disp(['SVM (Opt)       - R²: ', num2str(mean_r2_svm), ' | RMSE: ', num2str(mean_rmse_svm), ' | MAE: ', num2str(mean_mae_svm)]);
disp(['MLP (Opt)       - R²: ', num2str(mean_r2_mlp), ' | RMSE: ', num2str(mean_rmse_mlp), ' | MAE: ', num2str(mean_mae_mlp)]);


% =========================================================
% Q1 JOURNAL AESTHETIC VISUALIZATIONS
% =========================================================

aesthetics = @() set(gca, 'FontName', 'Times New Roman', 'FontSize', 12, ...
                     'LineWidth', 1.2, 'Box', 'on', 'GridAlpha', 0.15, 'MinorGridAlpha', 0.1);

% ---------------------------------------------------------
% 0. Original Line Plot (CNN-LSTM only for clarity)
% ---------------------------------------------------------
figure('Position', [100, 100, 700, 500], 'Color', 'w');
plot(Y_test_all, '-o', 'Color', [0.15 0.15 0.15], 'LineWidth', 1.5, 'MarkerSize', 6, 'MarkerFaceColor', [0.6 0.6 0.6], 'DisplayName', 'Actual Data'); hold on;
plot(Y_pred_all, '--s', 'Color', [0.8 0.1 0.1], 'LineWidth', 1.5, 'MarkerSize', 6, 'MarkerFaceColor', [0.9 0.4 0.4], 'DisplayName', 'Predicted Model (CNN-LSTM)');
xlabel('Test Sample Index', 'FontWeight', 'bold'); ylabel('NO_x Conversion Ratio', 'FontWeight', 'bold');
title('Actual vs. Predicted NO_x Conversion Ratio (5-Fold CV)');
legend('Location', 'best', 'EdgeColor', 'k'); grid on;
aesthetics();
exportgraphics(gcf, 'LinePlot_Q1.png', 'Resolution', 600);

% ---------------------------------------------------------
% 0b. Scatter Plots (Ayrı Ayrı: CNN-LSTM, SVM, MLP)
% ---------------------------------------------------------
min_val = min([Y_test_all; Y_pred_all; Y_pred_svm_all; Y_pred_mlp_all]); 
max_val = max([Y_test_all; Y_pred_all; Y_pred_svm_all; Y_pred_mlp_all]);

% 1. CNN-LSTM Scatter
figure('Position', [100, 100, 600, 600], 'Color', 'w');
scatter(Y_test_all, Y_pred_all, 60, [0.1 0.4 0.7], 'filled', 'MarkerEdgeColor', 'k', 'LineWidth', 0.8); hold on;
plot([min_val, max_val], [min_val, max_val], 'k--', 'LineWidth', 2);
xlabel('Actual NO_x Conversion Ratio', 'FontWeight', 'bold'); ylabel('Predicted NO_x Conversion Ratio', 'FontWeight', 'bold');
title(sprintf('CNN-LSTM Prediction Accuracy\n(R^2 = %.3f, RMSE = %.3f, MAE = %.3f)', mean_r2, mean_rmse, mean_mae));
grid on; axis square; aesthetics();
exportgraphics(gcf, 'ScatterPlot_CNNLSTM_Q1.png', 'Resolution', 600);

% 2. SVM Scatter
figure('Position', [150, 150, 600, 600], 'Color', 'w');
scatter(Y_test_all, Y_pred_svm_all, 60, [0.2 0.6 0.3], 'filled', 'MarkerEdgeColor', 'k', 'LineWidth', 0.8); hold on;
plot([min_val, max_val], [min_val, max_val], 'k--', 'LineWidth', 2);
xlabel('Actual NO_x Conversion Ratio', 'FontWeight', 'bold'); ylabel('Predicted NO_x Conversion Ratio', 'FontWeight', 'bold');
title(sprintf('SVM Prediction Accuracy\n(R^2 = %.3f, RMSE = %.3f, MAE = %.3f)', mean_r2_svm, mean_rmse_svm, mean_mae_svm));
grid on; axis square; aesthetics();
exportgraphics(gcf, 'ScatterPlot_SVM_Q1.png', 'Resolution', 600);

% 3. MLP Scatter
figure('Position', [200, 200, 600, 600], 'Color', 'w');
scatter(Y_test_all, Y_pred_mlp_all, 60, [0.7 0.4 0.1], 'filled', 'MarkerEdgeColor', 'k', 'LineWidth', 0.8); hold on;
plot([min_val, max_val], [min_val, max_val], 'k--', 'LineWidth', 2);
xlabel('Actual NO_x Conversion Ratio', 'FontWeight', 'bold'); ylabel('Predicted NO_x Conversion Ratio', 'FontWeight', 'bold');
title(sprintf('MLP Prediction Accuracy\n(R^2 = %.3f, RMSE = %.3f, MAE = %.3f)', mean_r2_mlp, mean_rmse_mlp, mean_mae_mlp));
grid on; axis square; aesthetics();
exportgraphics(gcf, 'ScatterPlot_MLP_Q1.png', 'Resolution', 600);

% ---------------------------------------------------------
% 1. Boxplot (Tüm Modeller Eklendi)
% ---------------------------------------------------------
figure('Position', [100, 100, 750, 500], 'Color', 'w');
h = boxplot([Y_test_all, Y_pred_all, Y_pred_svm_all, Y_pred_mlp_all], ...
    'Labels', {'Actual Data', 'CNN-LSTM', 'SVM', 'MLP'}, 'Colors', 'k', 'Symbol', 'o');
set(h, 'LineWidth', 1.5); 
ylabel('NO_x Conversion Ratio', 'FontWeight', 'bold');
title('Distribution Comparison: Actual vs. Predicted Models');
grid on; set(gca, 'YGrid', 'on', 'XGrid', 'off');
aesthetics();
exportgraphics(gcf, 'Boxplot_Comparison_All_Q1.png', 'Resolution', 600);

% ---------------------------------------------------------
% 2. Feature Importance Rank (Permutation based)
% ---------------------------------------------------------
baseline_pred = double(predict(net, num2cell(X_data, 2))) * Y_std + Y_mean;
baseline_rmse = sqrt(mean((baseline_pred - Y_data_raw).^2));

feat_imp = zeros(numFeatures, 1);
for f = 1:numFeatures
    X_perm = X_data;
    X_perm(:, f) = X_perm(randperm(numSamples), f); 
    perm_pred = double(predict(net, num2cell(X_perm, 2))) * Y_std + Y_mean;
    perm_rmse = sqrt(mean((perm_pred - Y_data_raw).^2));
    feat_imp(f) = perm_rmse - baseline_rmse; 
end

figure('Position', [100, 100, 600, 500], 'Color', 'w');
[sorted_imp, sort_idx] = sort(feat_imp, 'descend');
b = bar(sorted_imp, 'FaceColor', [0.15 0.5 0.65], 'EdgeColor', 'k', 'LineWidth', 1.2);
b.BarWidth = 0.6;
xticklabels(arrayfun(@(x) sprintf('Feature %d', x), sort_idx, 'UniformOutput', false));
ylabel('\Delta RMSE (Error Increase)', 'FontWeight', 'bold');
title('Permutation Feature Importance (CNN-LSTM)');
grid on; set(gca, 'YGrid', 'on', 'XGrid', 'off');
aesthetics();
exportgraphics(gcf, 'Feature_Importance_Q1.png', 'Resolution', 600);

% ---------------------------------------------------------
% 3. Uncertainty Analysis (Bootstrap Resampling - CNN-LSTM)
% ---------------------------------------------------------
nBoot = 1000;
bootRMSE = zeros(nBoot, 1);
nTest = length(Y_test_all);
for b = 1:nBoot
    idx = randi(nTest, nTest, 1); 
    bootRMSE(b) = sqrt(mean((Y_pred_all(idx) - Y_test_all(idx)).^2));
end

bootRMSE_sorted = sort(bootRMSE);
ci95_lower = bootRMSE_sorted(round(0.025 * nBoot));
ci95_upper = bootRMSE_sorted(round(0.975 * nBoot));
mean_boot_rmse = mean(bootRMSE);

figure('Position', [100, 100, 700, 500], 'Color', 'w');
histogram(bootRMSE, 30, 'FaceColor', [0.6 0.6 0.6], 'EdgeColor', 'w', 'FaceAlpha', 0.8); hold on;
xline(mean_boot_rmse, '-', 'Color', [0.8 0.1 0.1], 'LineWidth', 2.5, 'DisplayName', 'Mean RMSE');
xline(ci95_lower, '--', 'Color', [0.1 0.1 0.8], 'LineWidth', 2, 'DisplayName', '95% CI Lower');
xline(ci95_upper, '--', 'Color', [0.1 0.1 0.8], 'LineWidth', 2, 'DisplayName', '95% CI Upper');
xlabel('Root Mean Square Error (RMSE)', 'FontWeight', 'bold'); ylabel('Frequency', 'FontWeight', 'bold');
title('Uncertainty Analysis: Bootstrap Resampling (1000 Iterations)');
legend('Location', 'best', 'EdgeColor', 'k'); grid on;
aesthetics();
exportgraphics(gcf, 'Uncertainty_Bootstrap_Q1.png', 'Resolution', 600);

% ---------------------------------------------------------
% 4. Monte Carlo Simulation Contour Graph
% ---------------------------------------------------------
mc_samples = 10000;
min_f1 = min(X_data_raw(:,1)); max_f1 = max(X_data_raw(:,1));
min_f2 = min(X_data_raw(:,2)); max_f2 = max(X_data_raw(:,2));

mc_f1 = min_f1 + (max_f1 - min_f1) * rand(mc_samples, 1);
mc_f2 = min_f2 + (max_f2 - min_f2) * rand(mc_samples, 1);

mc_data_raw = [mc_f1, mc_f2];
mc_data_norm = (mc_data_raw - X_mean) ./ X_std;
mc_X = num2cell(mc_data_norm, 2);

mc_pred = predict(net, mc_X);
mc_pred = double(mc_pred); 
mc_pred_denorm = mc_pred * Y_std + Y_mean;

figure('Position', [100, 100, 700, 550], 'Color', 'w');
[xq, yq] = meshgrid(linspace(min_f1, max_f1, 150), linspace(min_f2, max_f2, 150));
zq = griddata(mc_f1, mc_f2, mc_pred_denorm, xq, yq, 'natural');

contourf(xq, yq, zq, 30, 'LineStyle', 'none'); 
colormap(turbo); 
c = colorbar;
c.Label.String = 'NO_x Conversion Ratio';
c.Label.FontName = 'Times New Roman';
c.Label.FontWeight = 'bold';
c.LineWidth = 1.2;

xlabel('Feature 1', 'FontWeight', 'bold'); ylabel('Feature 2', 'FontWeight', 'bold');
title('Monte Carlo Simulation: Model Response Surface');
aesthetics();
exportgraphics(gcf, 'MonteCarlo_Contour_Q1.png', 'Resolution', 600);

% ---------------------------------------------------------
% 5. Taylor Diagram (Tüm Modeller Eklendi)
% ---------------------------------------------------------
figure('Position', [100, 100, 700, 700], 'Color', 'w'); hold on;

std_ref = std(Y_test_all);
std_cnn = std(Y_pred_all);
R_cnn = corrcoef(Y_test_all, Y_pred_all); R_cnn = R_cnn(1,2);

std_svm_plot = std(Y_pred_svm_all);
R_svm_plot = corrcoef(Y_test_all, Y_pred_svm_all); R_svm_plot = R_svm_plot(1,2);

std_mlp_plot = std(Y_pred_mlp_all);
R_mlp_plot = corrcoef(Y_test_all, Y_pred_mlp_all); R_mlp_plot = R_mlp_plot(1,2);

max_std = max([std_ref, std_cnn, std_svm_plot, std_mlp_plot]) * 1.3;

t = linspace(0, pi/2, 100);
for r = linspace(0, max_std, 5)
    plot(r*cos(t), r*sin(t), '-', 'Color', [0.85 0.85 0.85], 'LineWidth', 0.8, 'HandleVisibility', 'off');
end
t_full = linspace(0, pi, 100);
for rms = linspace(0, max_std, 5)
    plot(std_ref + rms*cos(t_full), rms*sin(t_full), '--', 'Color', [0.3 0.8 0.3], 'LineWidth', 0.6, 'HandleVisibility', 'off');
end

for c_val = [0.1, 0.3, 0.6, 0.9, 0.95, 0.99]
    angle = acos(c_val);
    plot([0, max_std*cos(angle)], [0, max_std*sin(angle)], ':', 'Color', [0.6 0.6 0.6], 'LineWidth', 0.8, 'HandleVisibility', 'off');
    text(max_std*cos(angle)*1.03, max_std*sin(angle)*1.03, num2str(c_val), 'FontName', 'Times New Roman', 'FontSize', 10);
end

plot(std_ref, 0, 'kp', 'MarkerFaceColor', 'k', 'MarkerSize', 12, 'DisplayName', 'Reference (Actual)');
plot(std_cnn*R_cnn, std_cnn*sin(acos(R_cnn)), 'rs', 'MarkerFaceColor', 'r', 'MarkerSize', 10, 'LineWidth', 1.5, 'DisplayName', 'CNN-LSTM (Proposed)');
plot(std_svm_plot*R_svm_plot, std_svm_plot*sin(acos(R_svm_plot)), 'bo', 'MarkerFaceColor', 'b', 'MarkerSize', 10, 'LineWidth', 1.5, 'DisplayName', 'SVM (Optimized)');
plot(std_mlp_plot*R_mlp_plot, std_mlp_plot*sin(acos(R_mlp_plot)), 'g^', 'MarkerFaceColor', 'g', 'MarkerSize', 10, 'LineWidth', 1.5, 'DisplayName', 'MLP (Optimized)');

axis equal; xlim([0 max_std]); ylim([0 max_std]);
xlabel('Standard Deviation', 'FontWeight', 'bold'); ylabel('Standard Deviation', 'FontWeight', 'bold');
title('Taylor Diagram: Model Performance Comparison');
legend('Location', 'northeastoutside', 'EdgeColor', 'k');
aesthetics();
set(gca, 'Box', 'off');
exportgraphics(gcf, 'Taylor_Diagram_MultiModel_Q1.png', 'Resolution', 600);

% ---------------------------------------------------------
% 6. BENCHMARK COMPARISON BAR CHART
% ---------------------------------------------------------
figure('Position', [100, 100, 600, 500], 'Color', 'w');
models_labels = {'CNN-LSTM', 'SVM', 'MLP'};
rmse_vals = [mean_rmse, mean_rmse_svm, mean_rmse_mlp];
r2_vals = [mean_r2, mean_r2_svm, mean_r2_mlp];

yyaxis left
b1 = bar((1:3)-0.2, rmse_vals, 0.35, 'FaceColor', [0.8 0.25 0.25], 'EdgeColor', 'k', 'LineWidth', 1.2);
ylabel('RMSE (Düşük Daha İyi)', 'FontWeight', 'bold');
ylim([0, max(rmse_vals)*1.2]);
set(gca, 'YColor', [0.6 0.1 0.1]);

yyaxis right
b2 = bar((1:3)+0.2, r2_vals, 0.35, 'FaceColor', [0.2 0.45 0.75], 'EdgeColor', 'k', 'LineWidth', 1.2);
ylabel('R^2 Score (Yüksek Daha İyi)', 'FontWeight', 'bold');
ylim([0, 1.1]);
set(gca, 'YColor', [0.1 0.3 0.6]);

xticks(1:3);
xticklabels(models_labels);
title('Optimized Models Benchmark (5-Fold CV)');
legend([b1, b2], {'RMSE', 'R^2'}, 'Location', 'best', 'EdgeColor', 'k');
aesthetics();
set(gca, 'XGrid', 'off', 'YGrid', 'on', 'GridLineStyle', '--');
exportgraphics(gcf, 'Benchmark_Comparison_Q1.png', 'Resolution', 600);
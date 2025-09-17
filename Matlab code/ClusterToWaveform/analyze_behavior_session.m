function [pos_behavior, neg_behavior, pos_reward, neg_reward, aligned_behavior] = analyze_behavior_session(session_label, event_data, reward_data, trace_file, output_folder)


if ~exist(output_folder, 'dir')
    mkdir(output_folder);
end

fprintf('🔍 Analyzing session: %s\n', session_label);

imaging_data = readtable(trace_file);
timestamps = imaging_data{:,1};
alignment = cell(size(event_data,2), width(imaging_data)-1);

for j = 1:width(imaging_data)-1
    for i = 1:length(event_data)
        diffs = abs(timestamps - event_data(i)*1000);
        [~, idx] = min(diffs);

        if idx - 160 >= 1 && idx + 120 <= height(imaging_data)
            alignment{i,j} = imaging_data{idx-160:idx+120, j+1};
        else
            alignment{i,j} = [];
        end
    end
end

[rowCount, colCount] = size(alignment);
modulatedPositive = false(1, colCount);
modulatedNegative = false(1, colCount);
disp(size(alignment));
for j = 1:colCount
    validTrials = alignment(:,j);
    validTrials = validTrials(~cellfun(@isempty, validTrials));
    if isempty(validTrials), continue; end
    data = cell2mat(validTrials');
    data = data';
    avgPETH = mean(data, 1);
    baseline = avgPETH(1:100);
    baselineMean = mean(baseline);
    baselineStd = std(baseline);
    threshPositive = baselineMean + 2.326 * baselineStd;
    threshNegative = baselineMean - 2.326 * baselineStd;
    epoch = avgPETH(121:160);
    if any(conv(double(epoch > threshPositive), [1 1], 'valid') == 2)
        modulatedPositive(j) = true;
    end
    if any(conv(double(epoch < threshNegative), [1 1], 'valid') == 2)
        modulatedNegative(j) = true;
    end
end
aligned_behavior = alignment;

%% Plot Positive PETHs
positiveIdx = find(modulatedPositive);
numPositive = length(positiveIdx);
cols = ceil(sqrt(numPositive));
rows = ceil(numPositive / cols);

fig1 = figure('Visible','off');
for k = 1:numPositive
    neuronIndex = positiveIdx(k);
    trial_reward = alignment(:,neuronIndex);
    trial_reward = trial_reward(~cellfun(@isempty, trial_reward));
    data = cell2mat(trial_reward');
    avgPETH = mean(data, 1);
    time = linspace(-8, 6, length(avgPETH));
    subplot(rows, cols, k);
    plot(time, avgPETH);
    title(['Neuron ' num2str(neuronIndex)]);
    xlabel('Time (s)');
    ylabel('\DeltaF/F');
    xlim([-8, 6]);
end
saveas(fig1, fullfile(output_folder, [session_label '_positive_PETHs.png']));

%% Plot Negative PETHs
negativeIdx = find(modulatedNegative);
numNegative = length(negativeIdx);
cols = ceil(sqrt(numNegative));
rows = ceil(numNegative / cols);

fig2 = figure('Visible','off');
for k = 1:numNegative
    neuronIndex = negativeIdx(k);
    trial_reward = alignment(:,neuronIndex);
    trial_reward = trial_reward(~cellfun(@isempty, trial_reward));
    data = cell2mat(trial_reward');
    avgPETH = mean(data, 1);
    time = linspace(-8, 6, length(avgPETH));
    subplot(rows, cols, k);
    plot(time, avgPETH);
    title(['Neuron ' num2str(neuronIndex)]);
    xlabel('Time (s)');
    ylabel('\DeltaF/F');
    xlim([-8, 6]);
end
saveas(fig2, fullfile(output_folder, [session_label '_negative_PETHs.png']));

%% Plot Average PETHs
% Initialize storage
allPositivePETHs = [];
allNegativePETHs = [];

% Loop over positive neurons only
for j = find(modulatedPositive)
    validTrials = alignment(:, j);
    validTrials = validTrials(~cellfun(@isempty, validTrials));

    data = cell2mat(validTrials');
    data = data';
    avgPETH = mean(data, 1);  % 1 x timepoints

    allPositivePETHs = [allPositivePETHs; avgPETH];
end

% Loop over negative neurons only
for j = find(modulatedNegative)
    validTrials = alignment(:, j);
    validTrials = validTrials(~cellfun(@isempty, validTrials));

    data = cell2mat(validTrials');
    data = data';
    avgPETH = mean(data, 1);

    allNegativePETHs = [allNegativePETHs; avgPETH];
end

% Compute grand means
meanPositivePETH = mean(allPositivePETHs, 1);
meanNegativePETH = mean(allNegativePETHs, 1);

% Time vector (assuming 280 timepoints from -8s to 6s)
time = linspace(-8, 6, length(meanPositivePETH));

% Plot both on one figure
fig3 = figure('Visible','off');
plot(time, meanPositivePETH, 'r', 'LineWidth', 2); hold on;
plot(time, meanNegativePETH, 'b', 'LineWidth', 2);
xlabel('Time (s)');
ylabel('\DeltaF/F');
legend('Positive Neurons', 'Negative Neurons');
title('Average PETHs of Modulated Neurons');
grid off;
saveas(fig3, fullfile(output_folder, [session_label '_average_PETHs.png']));

%% Heatmap
nTimepoints = 281;
reward_aligned = nan(colCount, nTimepoints);
for j = 1:colCount
    trial_reward = alignment(:, j);
    trial_reward = trial_reward(~cellfun(@isempty, trial_reward));
    if ~isempty(trial_reward)
        data = cell2mat(trial_reward');
        reward_aligned(j, :) = mean(data, 2);
    end
end

zData = zscore(reward_aligned, 0, 2);
[~, sortIdx] = max(zData, [], 2);
[~, order] = sort(sortIdx);
zSorted = zData(order, :);

fig4 = figure('Visible','off');
imagesc(zSorted);
colormap hot;
colorbar;
xlabel('Time');
ylabel('Neuron');
title(['Heatmap - ' session_label]);
xticks([1, 100, 160, 220, 281]);
xticklabels({'-8s', '-3s', '0s', '3s', '6s'});
caxis([-2 2]);

saveas(fig4, fullfile(output_folder, [session_label '_heatmap.png']));


%% reward figures
cleaned = [];
for x = 1:length(reward_data)
    if isempty(cleaned) || abs(reward_data{x}-cleaned(end)) >= 1
        cleaned(end+1) = reward_data{x};
    end
end

alignment_reward = cell(size(cleaned,width(imaging_data)-1));
for j = 1:width(imaging_data)-1
    for i = 1:length(cleaned)
        % Compute absolute differences
        diffs = abs(timestamps - cleaned(i)*1000);
    
        % Find the index of the minimum difference
        [~, idx] = min(diffs);

        if idx - 160 >= 1 && idx + 120 <= height(imaging_data)
            alignment_reward{i,j} = imaging_data{idx-160:idx+120, j+1};
        else
            alignment_reward{i,j} = [];  % or NaN or something to indicate invalid
        end
    end
end

[rowCount, colCount] = size(alignment_reward);
modulatedPositive_reward = false(1, colCount);  % To flag each positively modulated neuron
modulatedNegative_reward = false(1, colCount);  % To flag each negatively modulated neuron

for j = 1:colCount
    % Stack trials for neuron j
    validTrials = alignment_reward(:,j);
    validTrials = validTrials(~cellfun(@isempty, validTrials));  % Remove empty cells
    trialCount = numel(validTrials);

    if trialCount == 0
        continue
    end

    % Stack data into matrix: rows = trials, cols = timepoints
    data = cell2mat(validTrials');  % Data: trialCount x 280
    data = data';  % Transpose to have timepoints as rows (1x280)

    % Average PETH
    avgPETH = mean(data, 1);

    % Compute baseline stats
    baseline = avgPETH(1:100);  % First 100 timepoints (baseline)
    baselineMean = mean(baseline);
    baselineStd = std(baseline);

    % Define significance threshold for positive modulation (99% threshold)
    threshPositive = baselineMean + 2.326 * baselineStd;  % 99% threshold (Z = 2.326)
    threshNegative = baselineMean - 2.326 * baselineStd;  % 99% threshold for negative modulation

    % Test if 2+ consecutive bins in -2s to 0s window exceed threshold
    epoch = avgPETH(161:180);  % Time window: 0s to 1s (index 141 to 180)

    % Positively modulated neurons: find consecutive bins above threshold
    isAbovePositive = epoch > threshPositive;
    if any(conv(double(isAbovePositive), [1 1], 'valid') == 2)
        modulatedPositive_reward(j) = true;
    end

    % Negatively modulated neurons: find consecutive bins below threshold
    isBelowNegative = epoch < threshNegative;
    if any(conv(double(isBelowNegative), [1 1], 'valid') == 2)
        modulatedNegative_reward(j) = true;
    end
end

numPositive = sum(modulatedPositive_reward)
numNegative = sum(modulatedNegative_reward)

% Assuming modulated is a logical vector: true for positively modulated neurons
% alignment is the cell array of neuron activity
fig5 = figure('Visible','off');

% Loop through each neuron and plot PETH for positively modulated neurons
%positivelyModulated = find(modulatedPositive);  % Indices of positively modulated neurons
positivelyModulatedIndices= find(modulatedPositive_reward);
% Define the grid size (5x5)
cols = ceil(sqrt(numPositive));
rows = ceil(numPositive / cols);

% Calculate how many rows and columns to display based on the number of neurons
for k = 1:numPositive
    neuronIndex = positivelyModulatedIndices(k);
    
    % Get the trials for this neuron (neuronIndex corresponds to the column)
    validTrials = alignment_reward(:,neuronIndex);
    validTrials = validTrials(~cellfun(@isempty, validTrials));  % Remove empty cells

    % Stack trials into a matrix: trialCount x 280
    data = cell2mat(validTrials');  % Transpose to get trials as rows
    
    % Calculate the average PETH across trials for this neuron
    avgPETH = mean(data, 1);
    
    % Create the time vector for the PETH plot (same length as avgPETH)
    time = linspace(-8, 6, length(avgPETH));  % Generate time vector from -8 to 6s
    
    % Plot PETH for this neuron
    subplot(rows, cols, k);  % Place the plot in a 5x5 grid
    plot(time, avgPETH);  % Plot against the generated time vector
    title(['Neuron ' num2str(neuronIndex) ' PETH']);
    xlabel('Time (s)');
    ylabel('Fluorescence change (\DeltaF/F)');
    xlim([-8, 6]);
    grid off;

saveas(fig5, fullfile(output_folder, ['reward_positive_PETHs.png']));
end

%% reward_negative_PETHs

% Assuming modulated is a logical vector: true for positively modulated neurons
% alignment is the cell array of neuron activity
fig6 = figure('Visible','off');

% Loop through each neuron and plot PETH for positively modulated neurons
%positivelyModulated = find(modulatedPositive);  % Indices of positively modulated neurons
negativeModulatedIndices = find(modulatedNegative_reward);
% Define the grid size
cols = ceil(sqrt(numNegative));
rows = ceil(numNegative / cols);

% Calculate how many rows and columns to display based on the number of neurons
for k = 1:numNegative
    neuronIndex = negativeModulatedIndices(k);
    
    % Get the trials for this neuron (neuronIndex corresponds to the column)
    validTrials = alignment_reward(:,neuronIndex);
    validTrials = validTrials(~cellfun(@isempty, validTrials));  % Remove empty cells

    % Stack trials into a matrix: trialCount x 280
    data = cell2mat(validTrials');  % Transpose to get trials as rows
    
    % Calculate the average PETH across trials for this neuron
    avgPETH = mean(data, 1);
    
    % Create the time vector for the PETH plot (same length as avgPETH)
    time = linspace(-8, 6, length(avgPETH));  % Generate time vector from -8 to 6s
    
    % Plot PETH for this neuron
    subplot(rows, cols, k);  % Place the plot in a 5x5 grid
    plot(time, avgPETH);  % Plot against the generated time vector
    title(['Neuron ' num2str(neuronIndex) ' PETH']);
    xlabel('Time (s)');
    ylabel('Fluorescence change (\DeltaF/F)');
    xlim([-8, 6]);
    grid off;
saveas(fig6, fullfile(output_folder, ['reward_negative_PETHs.png']));
end

%% Reward_average_PETHs

% Initialize storage
allPositivePETHs = [];
allNegativePETHs = [];

% Loop over positive neurons only
for j = find(modulatedPositive_reward)
    validTrials = alignment_reward(:, j);
    validTrials = validTrials(~cellfun(@isempty, validTrials));

    data = cell2mat(validTrials');
    data = data';
    avgPETH = mean(data, 1);  % 1 x timepoints

    allPositivePETHs = [allPositivePETHs; avgPETH];
end

% Loop over negative neurons only
for j = find(modulatedNegative_reward)
    validTrials = alignment_reward(:, j);
    validTrials = validTrials(~cellfun(@isempty, validTrials));

    data = cell2mat(validTrials');
    data = data';
    avgPETH = mean(data, 1);

    allNegativePETHs = [allNegativePETHs; avgPETH];
end

% Compute grand means
meanPositivePETH = mean(allPositivePETHs, 1);
meanNegativePETH = mean(allNegativePETHs, 1);

% Time vector (assuming 280 timepoints from -8s to 6s)
time = linspace(-8, 6, length(meanPositivePETH));

% Plot both on one figure
fig7 = figure('Visible','off');
plot(time, meanPositivePETH, 'r', 'LineWidth', 2); hold on;
plot(time, meanNegativePETH, 'b', 'LineWidth', 2);
xlabel('Time (s)');
ylabel('\DeltaF/F');
legend('Positive Neurons', 'Negative Neurons');
title('Average PETHs of Modulated Neurons');
grid off;
saveas(fig7, fullfile(output_folder, ['Reward_average_PETHs.png']));


%% Create a Venn diagram with the counts
A = find(modulatedPositive);           % First-press neurons
B = find(modulatedPositive_reward);    % Reward-related neurons

% Set intersections
Aonly = numel(setdiff(A, B))
Bonly = numel(setdiff(B, A))
Both  = numel(intersect(A, B))


% Example data: Number of neurons for first-press and reward-related neurons
firstPoke = Aonly; 
rewardRelated = Bonly; 
commonNeurons = Both;

fig8 = figure('Visible','off');
h = venn([firstPoke, rewardRelated, commonNeurons]);

% Set axis properties to ensure equal sizing of circles
axis equal;

% Getting the positions of the regions in the Venn diagram
% This function does not give direct access to the circle handles, but we can use the regions of the Venn diagram to manually add text

% Adding text to the first circle (first-press neurons)
text(-0.3, 0, num2str(firstPoke), 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', 'FontSize', 14, 'FontWeight', 'bold');

% Adding text to the second circle (reward-related neurons)
text(4.5, 0, num2str(rewardRelated), 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', 'FontSize', 14, 'FontWeight', 'bold');

% Adding text to the intersection (common neurons)
text(2.5, 0, num2str(commonNeurons), 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', 'FontSize', 14, 'FontWeight', 'bold');

% Add title
saveas(fig8, fullfile(output_folder, ['Venn Diagram First-Press and Reward-Related Neurons.png']));


%% reward_heatmap
nTimepoints = 281;
reward_aligned = nan(colCount, nTimepoints);
for j = 1:colCount
    trial_reward = alignment_reward(:, j);
    trial_reward = trial_reward(~cellfun(@isempty, trial_reward));
    if ~isempty(trial_reward)
        data = cell2mat(trial_reward');
        reward_aligned(j, :) = mean(data, 2);
    end
end

zData = zscore(reward_aligned, 0, 2);
[~, sortIdx] = max(zData, [], 2);
[~, order] = sort(sortIdx);
zSorted = zData(order, :);

fig9 = figure('Visible','off');
imagesc(zSorted);
colormap hot;
colorbar;
xlabel('Time');
ylabel('Neuron');
title(['Heatmap - reward']);
xticks([1, 100, 160, 220, 281]);
xticklabels({'-8s', '-3s', '0s', '3s', '6s'});
caxis([-2 2]);

saveas(fig9, fullfile(output_folder, ['reward_heatmap.png']));

% Assuming you already computed these:
% modulatedPositive, modulatedNegative, modulatedPositive_reward, modulatedNegative_reward

pos_behavior = find(modulatedPositive);
neg_behavior = find(modulatedNegative);
pos_reward   = find(modulatedPositive_reward);
neg_reward   = find(modulatedNegative_reward);


end
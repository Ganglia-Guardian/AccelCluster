close all;
clear;
clc;
% Get full path of current file
currentFilePath = mfilename('fullpath');

% Optionally get just the folder path (without filename)
[currentFolder, ~, ~] = fileparts(currentFilePath);

disp(['Full path: ', currentFilePath]);
disp(['Folder only: ', currentFolder]);

addpath(strcat(currentFolder,'\Utilities'))

%% Parameters
filename = 'event_windows_struct.mat';
%% Load .mat File
if exist(filename, 'file') ~= 2
    error('File "%s" not found.', filename);
end

data = load(filename, "event_windows", "type", "window_radius");

if ~isfield(data, 'event_windows') || ~isfield(data, 'type') || ~isfield(data, 'window_radius')
    error('Variable "Clusters" or "type" or "window_radius" not found in "%s".', filename);
end
fprintf('Loaded event_windows\n');

event_data = data.event_windows;
type = data.type;
window_radius = data.window_radius;
clear data;

%% Visualize Data
% Extract all labels
top_n = 20;
labels = event_data(:,2);

% Convert to string array if needed
if iscell(labels)
    labels = string(labels);
end

% Count frequency of each label
[unique_labels, ~, idx] = unique(labels);
counts = accumarray(idx, 1);

% Sort by frequency
[counts_sorted, sort_idx] = sort(counts, 'descend');
top_labels = unique_labels(sort_idx(1:min(top_n, end)));
top_counts = counts_sorted(1:min(top_n, end));

% Plot
figure;
bar(top_counts);
xticks(1:length(top_labels));
xticklabels(top_labels);
xtickangle(45); % Rotate labels for readability
ylabel('Count');
title(sprintf('Top %d Most Frequent Labels',top_n));
grid on;


if isequal(type, "triplet")
        incoming = input("Enter incoming cluster: ");
        reference = input("Enter reference cluster: ");
        outgoing = input("Enter outgoing cluster: ");
        neuron = input("Enter neuron: ");
        
        % --- Find matching rows ---
        % Construct triplet string to match
        target_label = char(string(incoming) + "→" + string(reference) + "→" + string(outgoing));
        
        matches = cellfun(@(cl) ...
            isequal(cl,target_label), ...
            event_data(:,2));
        matching_events = event_data(matches, :);

        % --- Plotting ---
        if isempty(matching_events)
            disp('No matching triplet events found.');
        else
            figure;
            num_matches = size(matching_events, 1);
        
            for i = 1:num_matches
                subplot(ceil(sqrt(num_matches)), ceil(sqrt(num_matches)), i);
                data_window = matching_events{i, 3};  % 40 x n matrix
                waveform = data_window(:, neuron);    % 40 x 1
                plot(waveform, 'b-', 'LineWidth', 1.5);
                hold on;
                xline(window_radius + 1, '--r');  % reference alignment point
                yline(0, '--k');
                title(sprintf('Event %d', i));
                xlabel('Sample');
                ylabel('Signal');
                grid on;
            end
        
            sgtitle(sprintf('Neuron %d | Triplet: %d → %d → %d', ...
                neuron, incoming, reference, outgoing));


            %Plotting Average
            % Compute and plot the average waveform
            all_waveforms = zeros(size(matching_events{1,3}, 1), num_matches);  % 40 x num_matches
            
            for i = 1:num_matches
                data_window = matching_events{i, 3};      % 40 x n matrix
                waveform = data_window(:, neuron);        % 40 x 1
                all_waveforms(:, i) = waveform;           % collect each waveform
            end
            
            avg_waveform = mean(all_waveforms, 2);        % average across columns
            
            % Plot the average
            figure;
            plot(avg_waveform, 'k-', 'LineWidth', 2);
            xline(window_radius + 1, '--r', 'Reference', 'LabelHorizontalAlignment', 'left');
            yline(0, '--k');
            xlabel('Sample');
            ylabel('Signal');
            title(sprintf('Average Waveform | Neuron %d | Triplet: %d → %d → %d', ...
                neuron, incoming, reference, outgoing));
            grid on;
        end
elseif isequal(type, "sequence") || isequal(type, "immobile")

        cluster = input("Enter cluster: ");
        neuron = input("Enter neuron: ");

        % --- Find matching rows ---
        matches = cellfun(@(cl) ...
            cl == cluster, ...
            event_data(:,2));
        matching_events = event_data(matches, :);

        if isempty(matching_events)
            disp('No matching cluster events found.');
        else
            figure;
            num_matches = size(matching_events, 1);
        
            for i = 1:num_matches
                subplot(ceil(sqrt(num_matches)), ceil(sqrt(num_matches)), i);
                data_window = matching_events{i, 3};  % 40 x n matrix
                waveform = data_window(:, neuron);    % 40 x 1
                plot(waveform, 'b-', 'LineWidth', 1.5);
                hold on;
                xline(window_radius + 1, '--r');  % reference alignment point
                yline(0, '--k');
                title(sprintf('Event %d', i));
                xlabel('Sample');
                ylabel('Signal');
                grid on;
            end
        
            sgtitle(sprintf('Neuron %d | %s | Cluster: %d', ...
                neuron, upper(type), cluster));

            % Compute and plot the average waveform
            all_waveforms = zeros(size(matching_events{1,3}, 1), num_matches);  % 40 x num_matches
            
            for i = 1:num_matches
                data_window = matching_events{i, 3};      % 40 x n matrix
                waveform = data_window(:, neuron);        % 40 x 1
                all_waveforms(:, i) = waveform;           % collect each waveform
            end
            
            avg_waveform = mean(all_waveforms, 2);        % average across columns
            
            % Plot the average
            figure;
            plot(avg_waveform, 'k-', 'LineWidth', 2);
            xline(window_radius + 1, '--r', 'Reference', 'LabelHorizontalAlignment', 'left');
            yline(0, '--k');
            xlabel('Sample');
            ylabel('Signal');
            title(sprintf('Average Waveform | Neuron %d | Triplet: %d → %d → %d', ...
                neuron, incoming, reference, outgoing));
            grid on;
        end
end


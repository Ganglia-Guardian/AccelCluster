function linkage_matrix = create_dendrogram(similarity_matrix, plot_title, max_height, save_flag, path, threshold)
    % CREATE_DENDROGRAM
    %   Creates and optionally saves a dendrogram from a similarity matrix.
    %
    %   linkage_matrix = create_dendrogram(similarity_matrix, plot_title, max_height, save_flag, path)
    %
    %   similarity_matrix : square similarity matrix
    %   plot_title        : title for the dendrogram
    %   max_height        : max height of dendrogram (y-axis limit)
    %   save_flag         : true/false, whether to save EPS and PNG
    %   path              : optional path for saving EPS (without extension)
    %   threshold              : optional decimal value for grouping
    
    if nargin < 3 || isempty(max_height)
        max_height = 0.1;
    end
    if nargin < 4
        save_flag = false;
    end
    if nargin < 5
        path = '';
    end
    if nargin < 6
        threshold = []; % optional
    end

    % --- Step 1: Symmetrize and clean matrix ---
    final_matrix = (similarity_matrix + similarity_matrix') / 2;
    final_matrix = abs(final_matrix);
    final_matrix(1:size(final_matrix,1)+1:end) = 0; % zero diagonal

    % --- Step 2: Convert to condensed distance vector ---
    %dist_matrix = 1 - final_matrix; % convert similarity -> distance
    %dist_matrix(1:size(final_matrix,1)+1:end) = 0; % ensure 0 diagonal
    dist_vector = squareform(final_matrix); % condensed form for linkage()

    % --- Step 3: Compute linkage (average linkage) ---
    linkage_matrix = linkage(dist_vector, 'average');

    % --- Step 4: Plot dendrogram ---
    figure('Position', [100, 100, 1000, 700]);
    labels = arrayfun(@(x) num2str(x), 1:size(similarity_matrix,1), 'UniformOutput', false);
     % `ColorThreshold` controls branch coloring — use a fraction of max height
    [H, T, outperm] = dendrogram(linkage_matrix, 0, ...
        'Labels', labels, ...
        'Orientation', 'top', ...
        'ColorThreshold', max_height * 5);  % adjust constant for more/fewer colors

    % --- Step 4a: Style to look like matplotlib ---
    title(plot_title, 'FontSize', 14, 'Interpreter', 'none');
    xlabel('Clusters', 'FontSize', 12);
    ylabel('Distance', 'FontSize', 12);
    ylim([0, max_height]);
    set(gca, 'FontSize', 10, 'XTickLabelRotation', 90);
    box on;
    grid on;
    set(gcf, 'Color', 'w');  % white background

    % Thicker colored lines
    set(H, 'LineWidth', 1.5);
    
     % --- Step 4b: Add threshold line if given ---
    if ~isempty(threshold)
        yline(threshold, '--r', 'LineWidth', 1.5); % <--- equivalent to plt.axhline()
    end


    % --- Step 5: Optionally save EPS and PNG ---
    if save_flag
        if isempty(path)
            safe_title = regexprep(plot_title, '[^\w\-_. ]', '_');
            safe_title = strrep(safe_title, ' ', '_');
            path = fullfile(pwd, [safe_title '.eps']);
        end

        [eps_dir, base_filename, ~] = fileparts(path);
        if ~isempty(eps_dir) && ~exist(eps_dir, 'dir')
            mkdir(eps_dir);
        end

        % Save EPS
        eps_path = fullfile(eps_dir, [base_filename '.eps']);
        print(eps_path, '-depsc', '-painters');
        fprintf('EPS saved to: %s\n', eps_path);

        % Save PNG in "png" folder next to EPS
        parent_dir = fileparts(eps_dir);
        png_dir = fullfile(parent_dir, 'png');
        if ~exist(png_dir, 'dir')
            mkdir(png_dir);
        end
        png_path = fullfile(png_dir, [base_filename '.png']);
        print(png_path, '-dpng', '-r300');
        fprintf('PNG saved to: %s\n', png_path);
    end
end

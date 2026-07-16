%% Step 3: FrametoVideo
% Get full path of current file
steamlinedFilePath = mfilename('fullpath');

% Get folder path of pipeline
[currentFolder, ~, ~] = fileparts(steamlinedFilePath);
[parentFolder, ~, ~] = fileparts(currentFolder);
disp(['Full path: ', steamlinedFilePath]);
disp(['Folder only: ', parentFolder]);

% go to folder with raw csv files to process
origin = parentFolder; % added 6/10/2025 by Hadent for easier implementation ( NO NEED TO CHANGE )
addpath(genpath(strcat(origin,'\Matlab code\Utilities\Offline')))
addpath(genpath(strcat(origin,'\Matlab code\Utilities\Online')))
addpath(genpath(strcat(origin,'\Matlab code\Utilities\Offline\Clustering Utilities')))

cd 'Combined_Results'

close all; 
clear;
tic;

load("pairedextractedacced.mat");

%frame2vid_specfic; %use after running into error during f2v step
if exist('DataOutput.mat','file')
    vars = who('-file', 'DataOutput.mat');
    if ismember('origin', vars)
        load("DataOutput.mat","origin")
    end
end

load("pairedextractedacced.mat");

whos parentFolder

frametovideoJan26th22(origin);
elapsedTime3 = toc;
fprintf('Step 3: FrametoVideo executed successfully.\n');
fprintf('Time taken: %.4f seconds\n', elapsedTime3);

m3 = memory
[user3,sys3] = memory
disp('Available virtual address space: ')
disp(sys3.VirtualAddressSpace.Available)
disp('Available system memory: ')
disp(sys3.SystemMemory.Available)
disp('Available physical memory: ')
disp(sys3.PhysicalMemory.Available)% Open a file for writing

fileID = fopen('RAM_report.txt', 'a');
fprintf(fileID, '\nPart 3: %.4f seconds\n', elapsedTime3);
fprintf(fileID, 'MaxPossibleArrayBytes: %e bytes\n', m3.MaxPossibleArrayBytes);
fprintf(fileID, 'MemAvailableAllArrays: %e bytes\n', m3.MemAvailableAllArrays);
fprintf(fileID, 'MemUsedMATLAB: %e bytes\n', m3.MemUsedMATLAB);
fprintf(fileID, 'Available virtual address space: %.4e\n', sys3.VirtualAddressSpace.Available);
fprintf(fileID, 'Available system memory: %.4e\n', sys3.SystemMemory.Available);
fprintf(fileID, 'Available physical memory: %.4e\n', sys3.PhysicalMemory.Available);
fclose(fileID);

%%
close all; 
clear;
tic;

if exist('DataOutput.mat','file')
    vars = who('-file', 'DataOutput.mat');
    if ismember('origin', vars)
        load("DataOutput.mat","origin")
    end
end
tc_frametovideoFeb11th25(origin);
elapsedTime4 = toc;
fprintf('Step 4: tc_FrametoVideo executed successfully.\n');
fprintf('Time taken: %.4f seconds\n', elapsedTime4);

m4 = memory
[user4,sys4] = memory
disp('Available virtual address space: ')
disp(sys4.VirtualAddressSpace.Available)
disp('Available system memory: ')
disp(sys4.SystemMemory.Available)
disp('Available physical memory: ')
disp(sys4.PhysicalMemory.Available)% Open a file for writing

fileID = fopen('RAM_report.txt', 'a');
fprintf(fileID, '\nPart 4: %.4f seconds\n', elapsedTime4);
fprintf(fileID, 'MaxPossibleArrayBytes: %e bytes\n', m4.MaxPossibleArrayBytes);
fprintf(fileID, 'MemAvailableAllArrays: %e bytes\n', m4.MemAvailableAllArrays);
fprintf(fileID, 'MemUsedMATLAB: %e bytes\n', m4.MemUsedMATLAB);
fprintf(fileID, 'Available virtual address space: %.4e\n', sys4.VirtualAddressSpace.Available);
fprintf(fileID, 'Available system memory: %.4e\n', sys4.SystemMemory.Available);
fprintf(fileID, 'Available physical memory: %.4e\n', sys4.PhysicalMemory.Available);
fclose(fileID);

%{
%% timer
totalTime = elapsedTime1 + elapsedTime2 + elapsedTime3
fprintf('Part 1: %.4f seconds\n', elapsedTime1);
fprintf('Part 2: %.4f seconds\n', elapsedTime2);
fprintf('Part 3: %.4f seconds\n', elapsedTime3);
fprintf('Time elapsed: %.4f seconds\n', totalTime);

% Open a file for writing
fileID = fopen('timing_results.txt', 'w');

% Write the timing data to the file
fprintf(fileID, 'Part 1: %.4f seconds\n', elapsedTime1);
fprintf(fileID, 'Part 2: %.4f seconds\n', elapsedTime2);
fprintf(fileID, 'Part 3: %.4f seconds\n', elapsedTime3);
fprintf(fileID, 'Time elapsed: %.4f seconds\n', totalTime);

% Close the file
fclose(fileID);
%}
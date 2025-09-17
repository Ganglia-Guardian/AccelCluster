% 5/22 - same as streamlined.m without processing avi data for less time
close all; 
clear;
clc;  

%% Step 1: Stitching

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

stitched_oac = strcat(parentFolder,'\stitched_novid.py'); % no need to change path unless moved outside main pipeline folder
python_env = 'C:\Users\gangliagurdian\.conda\envs\Accel\python.exe'; % still needs to be changed

arena = 0;
method = 0;

% The following is to determine axes orientation.
% (OF/SB, wired): +x +y +z (original JT)
% (OF/SB, wireless): -y -x -z
% (3D, wired): +y +z +x
% (3D, wireless): -x -z -y

while arena ~= 1 && arena ~= 2
    arena = input("Enter 1 for SB/OF or 2 for 3D Arena (AccelCluster Project is always 3D Arena option regardless of arena type of individual recordings): ");
end

while method ~= 1 && method ~= 2
    method = input ("Enter 1 for wired or 2 for wireless: ");
end


tic;
command = sprintf('"%s" "%s"', python_env, stitched_oac)
[status, cmdout] = system(command);

disp(cmdout)
% check if the system call was successful
if status == 0
    elapsedTime1 = toc;
    fprintf('Step 1: Stitching executed successfully.\n');
    fprintf('Time taken: %.4f seconds\n', elapsedTime1);
    cd('Combined_Results')
else
    fprintf('Error executing Python script: %s\n', cmdout);
    return;
end

m1 = memory
[user1,sys1] = memory
disp('Available virtual address space: ')
disp(sys1.VirtualAddressSpace.Available)
disp('Available system memory: ')
disp(sys1.SystemMemory.Available)
disp('Available physical memory: ')
disp(sys1.PhysicalMemory.Available)% Open a file for writing

fileID = fopen('RAM_report.txt', 'w');
fprintf(fileID, 'Part 1: %.4f seconds\n', elapsedTime1);
fprintf(fileID, 'MaxPossibleArrayBytes: %e bytes\n', m1.MaxPossibleArrayBytes);
fprintf(fileID, 'MemAvailableAllArrays: %e bytes\n', m1.MemAvailableAllArrays);
fprintf(fileID, 'MemUsedMATLAB: %e bytes\n', m1.MemUsedMATLAB);
fprintf(fileID, 'Available virtual address space: %.4e\n', sys1.VirtualAddressSpace.Available);
fprintf(fileID, 'Available system memory: %.4e\n', sys1.SystemMemory.Available);
fprintf(fileID, 'Available physical memory: %.4e\n', sys1.PhysicalMemory.Available);
fclose(fileID);

%% Step 2: Clustering Pipeline
%Pipeline4ZirongJTV2;
tic;
Pipeline4ZirongAxesShift(arena, method, origin);
elapsedTime2 = toc;
fprintf('Step 2: Clustering Pipeline executed successfully.\n');
fprintf('Time taken: %.4f seconds\n', elapsedTime2);

m2 = memory
[user2,sys2] = memory
disp('Available virtual address space: ')
disp(sys2.VirtualAddressSpace.Available)
disp('Available system memory: ')
disp(sys2.SystemMemory.Available)
disp('Available physical memory: ')
disp(sys2.PhysicalMemory.Available)% Open a file for writing

fileID = fopen('RAM_report.txt', 'a');
fprintf(fileID, '\nPart 2: %.4f seconds\n', elapsedTime2);
fprintf(fileID, 'MaxPossibleArrayBytes: %e bytes\n', m2.MaxPossibleArrayBytes);
fprintf(fileID, 'MemAvailableAllArrays: %e bytes\n', m2.MemAvailableAllArrays);
fprintf(fileID, 'MemUsedMATLAB: %e bytes\n', m2.MemUsedMATLAB);
fprintf(fileID, 'Available virtual address space: %.4e\n', sys2.VirtualAddressSpace.Available);
fprintf(fileID, 'Available system memory: %.4e\n', sys2.SystemMemory.Available);
fprintf(fileID, 'Available physical memory: %.4e\n', sys2.PhysicalMemory.Available);
fclose(fileID);
close all; 
clear;
clc;  

%% pipeline to process data for online project
% go to folder with raw csv files to process
addpath(genpath('C:\Users\gangliagurdian\Desktop\Unsupervised Learning\unsupervised\Matlab code\Utilities\Offline'))
addpath(genpath('C:\Users\gangliagurdian\Desktop\Unsupervised Learning\unsupervised\Matlab code\Utilities\Online'))
addpath(genpath('C:\Users\gangliagurdian\Desktop\Unsupervised Learning\unsupervised\Matlab code\Utilities\Offline\Clustering Utilities'))

%% import files
% matrix = csvread('MyCsvFileName.csv',1,0);

savedname='imported';%define name to save imported csv

[importedcsv]= ImportCSVJT(savedname)%function [importedcsv] = ImportCSVJT(savedname) 

for i=1:sum(~cellfun(@isempty,{importedcsv.name})) %print out content of structure to enable next step
    printimportcsv{i,1}=importedcsv(i).name
    printimportcsv{i,2}=importedcsv(i).csv
    printimportcsv{i,3}=i

    %added 2/27 so we don't have to hardcode csv locations in the struct or
    %change file names anymore - Kaia
    if contains(importedcsv(i).name, "motion", IgnoreCase=true)
        list = i;
    elseif contains(importedcsv(i).name, "timestamp", IgnoreCase=true)
        camlist = i;
    else
        fprintf("Error: no files with ""motion"" or ""timestamp"" in the title")
        return
    end
end

%look at output "importedcsv" to select array of position to input for
%AccTruncJT next step.

%% Prompt for motion data trunction 
%list = 1; %input array of positions to process for AccTruncJT function, have importedcsv loaded in workspace

%% Prompt for cam data processing
%camlist = 2; %input array of positions to process for CamTruncJT function, have importedcsv loaded in workspace

%% Prompt for pairing input information
%pairlist = [1,2]; %input array of positions to process for AccTruncJT function, have importedcsv loaded in workspace
pairlist = [list, camlist];

%% Process motion and basestation input/output data

% [extractedcsv, fullname] = AccTruncJT(importedcsv,list)

% [extractedcsv, fullname] = AccTruncOnlyJT(importedcsv, list)

[extractedcsv, fullname] = AccTruncPulseJT(importedcsv,list)  % use when %  you have register 37


%% Process Cam data

%[importedcsv] = CamProcessJT(importedcsv,camlist) % function [extractedcamcsv] = CamProcessJT(importedcsv,camlist) 
[importedcsv] = CamProcessJT_Adjusted_new(importedcsv,camlist)

%%% Process Zirong`s open field Gpe projection to Pf data
% TotAccelBA(:,1) = extractedcsv.motiontime(:,1) - extractedcsv.motiontime(1:1);
% TotAccelBA(:,2) = Sensor.accel.totAccelBA(:,1);  
% TriggerTS = ?
%% Pair motion/led/cam data in extractedcsv

% [motcampairedstruct] = PairVidMotJT(extractedcsv, extractedledcsv, importedcsv,pairlist)
[motcamledpairedstruct] = PairVidMotLEDJTZirong(extractedcsv, importedcsv, pairlist)
save('motcamledpairedstruct');
%% Acc Quality check

[pairedextractedacced]=AccCounter(motcamledpairedstruct)  %calculates data loss from motion sensor
save('pairedextractedacced');
%% Plot acc/gyro and quality check data
figure(1);
PlotMotionJT(pairedextractedacced,3); %plot both acc and gyro.  Add data loss plot next
savefig('Figure 1_QC.fig');
%% Classify Motion Data

fileid = 1; %input array of positions to process for AccTruncJT function, have importedcsv loaded in workspace

%added on 3/27 to monitor memory usage
mvp = memory
[uservp,sysvp] = memory
disp('Available virtual address space: ')
disp(sysvp.VirtualAddressSpace.Available)
disp('Available system memory: ')
disp(sysvp.SystemMemory.Available)
disp('Available physical memory: ')
disp(sysvp.PhysicalMemory.Available)% Open a file for writing

fileID = fopen('RAM_report.txt', 'a');
fprintf(fileID, '\nPre VPAPP\n');
fprintf(fileID, 'MaxPossibleArrayBytes: %e bytes\n', mvp.MaxPossibleArrayBytes);
fprintf(fileID, 'MemAvailableAllArrays: %e bytes\n', mvp.MemAvailableAllArrays);
fprintf(fileID, 'MemUsedMATLAB: %e bytes\n', mvp.MemUsedMATLAB);
fprintf(fileID, 'Available virtual address space: %.4e\n', sysvp.VirtualAddressSpace.Available);
fprintf(fileID, 'Available system memory: %.4e\n', sysvp.SystemMemory.Available);
fprintf(fileID, 'Available physical memory: %.4e\n', sysvp.PhysicalMemory.Available);
fclose(fileID);

[Clusters, Sensor]=VPAPPZirong(pairedextractedacced,fileid)  %200_4_1000
% [Clusters, Sensor]=VPAPPZirong_200_4_1000(pairedextractedacced,fileid)  %can only get
% [Clusters, Sensor]=VPAPPZirong_500_16_2000(pairedextractedacced,fileid)  %can only get

%% Plot exemplars ADD IN CODE to load Library necessary, save Library as single file under cluster, delete other names?

% go to results --> test1 --> session_1_out.mat --> get Library in
% workspace  

%code below should automatically load Library
% addpath(genpath(fileparts(pwd)));
% Librarylocation = dir('**/*.mat');
% for libraryfinder = 1:length(Librarylocation)
%     if(strcmp(Librarylocation(libraryfinder,1).name,'session_1_out.mat') == 1)
%         load(Librarylocation(libraryfinder,1).name);
%     end
% end
if exist('./Results/test1/session_1_out.mat', 'file')
    fprintf('Loading session file from expected Results/test1 directory\n');
    load('./Results/test1/session_1_out.mat');
else
   error('Could not find session_1_out.mat in dedicated subdirectory');
end

figure(1);
imagesc(Library.exemplars)
savefig('Figure 2_clusters.fig');

save('Library',"Library")

%%%%
% ---- EXPORT what goes into Figure 2 to Excel ----
X = Library.exemplars;

% Create readable row/column labels (optional but nice)
rowNames = strcat("Row_", string(1:size(X,1)))';
colNames = strcat("Col_", string(1:size(X,2)));

% Convert to table so Excel has headers
T = array2table(X, "VariableNames", colNames);
T = addvars(T, rowNames, "Before", 1, "NewVariableNames", "RowID");

% Write to Excel
excelFile = fullfile(pwd, "Figure2_exemplars.xlsx");
writetable(T, excelFile, "Sheet", "Figure2_Data");

fprintf("Exported Figure 2 data to: %s\n", excelFile);

% (Optional) also export raw matrix without headers to a second sheet
writematrix(X, excelFile, "Sheet", "RawMatrix");

disp(fieldnames(Library))
%%%%

%% USE BELOW WHEN YOU HAVE REGISTER 35 IN YOU MOTION DATA FILE (CAM INPUT DI1)

%% Account for Cam frame loss in pulsetime before pairing cluster label with motion data

[pairedextractedacced] = FrameLossPulseTimeJT(pairedextractedacced);

%% Pair Cluster label with Motion Data 
% [AccTrunc34trunc] = ClusterToMotionDataJT(pairedextractedacced,fileid)  %lost segments
[AccTrunc34trunc] = Cluster2MotionJT2(pairedextractedacced,fileid, Clusters);
save('AccTrunc34trunc','-v7.3'); % save this to view videos for individual culsters
%% Go from cluster point to video frame

% Create a temporary working folder to store the image sequence in the experiment folder.
workingDir = ('./aviimages');
if ~exist((workingDir))
    mkdir(workingDir);
end

vidDir = ('./VideoAnalysis/');
if ~exist((vidDir))
    mkdir(vidDir);
end

% have aviimages folder filled
[imageNames]=imageNamesJT(workingDir)

%before using below, convert video to lower framesize (ex. 400x...) and
%grayscale on handbrake --> mp4 file at RF28. Convert mp4 file to images on
%spyder/python, enter files into above framsspyder folder.

% specify frame
% frame = 53630

% Input acc window size to frame number

winsize = 60; %data points in a 20 
motionfreq = 200; %200hz motion
framerate= 60; %30 frames per sec
framerateori = 30; %framerate of original movie

% Display video window size

framewin=[1 1] %1 1 is good for immediate action
beforeframe=framewin(:,1); %multiples of winsize
afterframe=framewin(:,2); %multiples of winsize
repeats=5;
framerate=5;


% cluster = 20;

% MovClustSaveJT(imageNames, AccTrunc34trunc, Library, cluster , 30, 5) %(imageNames, AccTrunc34trunc, Library, cluster, framerate, repeats)

%  output = ClusterVidJT(AccTrunc34trunc,frame, winsize, motionfreq, framerate, framewin)

%% Play video of individual clusters

% %MovClustJT.m . % have a workspace with imageNames, AccTrunc34trunc, Library.
% prompt = 'Please enter cluster number to display: ';
% cluster = input(prompt)
% prompt = 'Please enter framerate to display: ';
% framerate = input(prompt)
% prompt = 'Please enter number of times to repeat each individual: '
% repeats = input(prompt)

% winsize=60;

% cluster = 21;
% MovClustSaveJT(imageNames, AccTrunc34trunc, Library, cluster, framerate, repeats,winsize, framerateori)

% MovClustSaveJT(imageNames, AccTrunc34trunc, Library, cluster , 30, 5) %(imageNames, AccTrunc34trunc, Library, cluster, framerate, repeats)

% repeats=5;
% framerate=5;

% MovClustJTRui(imageNames, AccTrunc34trunc, Library, cluster, framerate, repeats, beforeframe, afterframe, winsize, motionfreq)

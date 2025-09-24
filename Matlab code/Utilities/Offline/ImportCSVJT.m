function [importedcsv] = ImportCSVJT(savedname) 

%savedname should be surrounded by ' ' 
%use function with files in current directory

% mkdir('/Users/jonathantang/Documents/MATLAB/')
% addpath(genpath('/Users/jonathantang/Documents/MATLAB/'))

% d='\Users\jonathantang\Documents\MATLAB\Online Project\12-6-17-bl6acctesta3'  % your folder
f=dir('*.csv')
%savedname='12-6-17-bl6acctesta3-importedcsv'

% for k=1:numel(f)
%  importedcsv{k,1}=csvread(f(k).name,2); %read from row 2 onwards - ignores header
%  importedcsv{k,2}=f(k).name;
%  importedcsv{k,3}=k;
% end

arbitrarythreshold=7;%to tell acc data (10-13 columns) from cam data (2 columns)
importedcsv=struct('name',{},'csv',{}, 'full_sized',{}); %create struct 
usedaccprocessing=0; %acc processing counter
usedcamprocessing=0; %cam processing counter
ledregister=73; %unique to led timestamp file.  use after isolate command 3

%for k=1:numel(f)
%    file_info = dir(f(k).name);
%    if file_info.bytes == 0
%        a = [];
%        importedcsv(k).name = f(k).name;
%        importedcsv(k).csv = a;
%        fprintf('Skipping empty file: %s\n', f(k).name);
%        continue;
%    end
%    
%   
%
%    a=csvread(f(k).name,1);
%    importedcsv(k).name=f(k).name;
%    if length(a(1,:)) >= arbitrarythreshold
%         importedcsv(k).csv=csvread(f(k).name,1); %read acc files
%         usedaccprocessing=usedaccprocessing+1 % report number of processed acc/led files
%    elseif length(a(1,:)) < arbitrarythreshold
%         importedcsv(k).csv=dlmread(f(k).name); %read camera timestamp files
%         usedcamprocessing=usedcamprocessing+1 % report number of processed cam files
%    end
%end

for k = 1:numel(f) % Added by Hadent to make it work with csv with strings
        file_info = dir(f(k).name);
        if file_info.bytes == 0
            importedcsv(k).name = f(k).name;
            importedcsv(k).csv = [];
            fprintf('Skipping empty file: %s\n', f(k).name);
            continue;
        end

         % Load file into a table (handles text + numbers)
        T = readtable(f(k).name, 'PreserveVariableNames', true);

        % Keep only numeric columns
        numericData = T{:, vartype("numeric")};

        % Save both
        importedcsv(k).name = f(k).name;
        importedcsv(k).csv = numericData;   % numeric-only
        importedcsv(k).full_sized = T;      % full table (all data

        % Check column count
        if size(numericData, 2) >= arbitrarythreshold
            usedaccprocessing = usedaccprocessing + 1;
            fprintf('Processed acc file: %s\n', f(k).name);
        else
            usedcamprocessing = usedcamprocessing + 1;
            fprintf('Processed cam file: %s\n', f(k).name);
        end
    end

%save into folder
save(savedname,'importedcsv', '-v3.7');

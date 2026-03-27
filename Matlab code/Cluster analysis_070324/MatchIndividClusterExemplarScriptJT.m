% import files

% d='C:\Users\Ziron\Desktop\Matlab\Closed_loop\Cluster analysis\FP2'  % your folder
close all; 
clear;
clc;  
f=dir('*.mat')

origin = 'C:\Users\gangliagurdian\Desktop\Unsupervised Learning\unsupervised\EntirePipeline'
addpath(genpath(strcat(origin,'\Matlab code\Utilities\Offline')))
addpath(genpath(strcat(origin,'\Matlab code\Utilities\Online')))
addpath(genpath(strcat(origin,'\Matlab code\Utilities\Offline\Clustering Utilities')))
addpath(genpath(strcat(origin,'\Matlab code\Utilities\subtightplot.m')))
addpath(genpath(strcat(origin,'\Matlab code\Utilities\Offline')))
addpath(genpath(strcat(origin,'\Matlab code\Cluster analysis_070324')))

savedname='imported';%define name to save imported csv
%%
%[importedcsv]= ImportCSVJT(savedname)%function [importedcsv] = ImportCSVJT(savedname) 

%savedname should be surrounded by ' ' 
%use function with files in current directory

% mkdir('/Users/jonathantang/Documents/MATLAB/')
% addpath(genpath('/Users/jonathantang/Documents/MATLAB/'))

% d='C:\Users\Ziron\Desktop\Matlab\Closed_loop\Cluster analysis\Cal_light17to22'  % your folder
% f=dir('*.mat')
%savedname='12-6-17-bl6acctesta3-importedcsv'

% for k=1:numel(f)
%  importedcsv{k,1}=csvread(f(k).name,2); %read from row 2 onwards - ignores header
%  importedcsv{k,2}=f(k).name;
%  importedcsv{k,3}=k;
% end

importedmat=struct('name',{},'mat',{}); %create struct 

for k=1:numel(f)
    a=load(f(k).name);
    importedmat(k).name=f(k).name;
    importedmat(k).mat=a;

end

%save into folder
save(savedname,'importedmat');


%%
for i=1:sum(~cellfun(@isempty,{importedmat.name})) %print out content of structure to enable next step
    printimportmat{i,1}=importedmat(i).name
    printimportmat{i,2}=importedmat(i).mat
    printimportmat{i,3}=i
end

%look at output "importedcsv" to select array of position to input for
%AccTruncJT next step.

%% Prompt for choosing Library to match exemplars to
prompt = 'Which Library would you like to use for cluster exemplar matching to? ';
list = input(prompt) %input library position in printimportmat

%% Prompt for choosing cluster to match exemplars to

matchinglibrarystruct = importedmat(list).mat;

matchinglibrary=matchinglibrarystruct.Library;

figure
imagesc(matchinglibrary.exemplars)
% 
% prompt = 'Based on figure, Which cluster exemplar would you like to use for cluster exemplar matching? ';
% desiredmatchingcluster = input(prompt) %input library position in printimportmat
% 
%% Match cluster exemplars

matchindividclstexempresults = [];
matchindividclstexempresults = struct;
cluster_mins = [];
p=1;
for z=1:sum(~cellfun(@isempty,{importedmat.name}))
    targetcluster=0;

    matchindividclstexempresults(z).testlibrary=[];
    matchindividclstexempresults(z).matchinglibrary=[];
    testlibrarystruct=[];
    testlibrary=[];
    if z~=list
        testlibrarystruct= importedmat(z).mat;
        testlibrary=testlibrarystruct.Library;
        
        count=0;
        
        if targetcluster==0
            
            redoclustermatch=[];
            
            for m=1:length(matchinglibrary.exemplars(:,1))
                targetcluster=m;
                count=count+1
                % cluster processing
                
%                 for i=1:length(targetcluster(1,:))
%                     tempfile=[];
%                     tempfile=cell2mat(matchinglibrary.clusters(1,targetcluster(1,i)));
%                     ProcessInput.thresh30top(1,i)=prctile(tempfile(:,30),100);
%                     ProcessInput.thresh30bot(1,i)=prctile(tempfile(:,30),0);
%                 end
                
                %redo cluster matching with emd on offline histogram sets
                
                testexemplar=[];
                
                for k=1:length(testlibrary.exemplars(:,1))
                    testexemplar=testlibrary.exemplars(k,:);
                    outcome=[];
                    exemplarset=matchinglibrary.exemplars;
                    
                    
                    for y=1:length(matchinglibrary.exemplars(:,1))
                        outcome(y,1)=emd(testexemplar,exemplarset(y,:),[1 11;12 22;23 28;29 30]);
                    end
                    
                    if any(outcome(targetcluster,1)==min(outcome(:,1))) %& unique(ProcessInput.thresh30bot <= testexemplar(1,30)) & unique(ProcessInput.thresh30top >= testexemplar(1,30)) %outHist(1,30)
                        redoclustermatch(m,k)=1;
                        cluster_mins(end + 1,1) = min(outcome(:,1));
                    else
                        redoclustermatch(m,k)=0;
                    end
                end
            end
            
            matchindividclstexempresults(z).redoclustermatch=redoclustermatch;
            matchindividclstexempresults(z).testlibrary=testlibrary;
            matchindividclstexempresults(z).matchinglibrary=matchinglibrary;
            
        end
    end
    
    
end


%% pull out relevant clusters

for z=1:sum(~cellfun(@isempty,{importedmat.name}))
    
    if z~=list

matchindividclstexempresults(z).sumclstmatch=sum(matchindividclstexempresults(z).redoclustermatch,2);
matchindividclstexempresults(z).uniqueclstmatch=find(matchindividclstexempresults(z).sumclstmatch==1);
for i=1:length(matchindividclstexempresults(z).redoclustermatch(:,1))
  [row col] =  find(matchindividclstexempresults(z).redoclustermatch(i,:)>0);
  matchindividclstexempresults(z).matchid{i,1}=col;
  temp=matchindividclstexempresults(z).redoclustermatch(i,:);
end
  matchindividclstexempresults(z).testmatchid=matchindividclstexempresults(z).matchid(find(cellfun('length',matchindividclstexempresults(z).matchid)==1),1)

    end
end

%% Plot clusters that can be chosen
columns = (sum(~cellfun(@isempty,{importedmat.name}))-1)*2;
rows=1;
universalmatchinglibraryclusters={};
figure
count=1;
for z=1:sum(~cellfun(@isempty,{importedmat.name}))
    if z~=list
        matchinglibrary=matchindividclstexempresults(z).matchinglibrary;
        testlibrary=matchindividclstexempresults(z).testlibrary;

        for x=1
subtightplot(rows,columns,count,[0.07 0.02],[],[])
count=count+1;
ylist=[];
ylist = matchindividclstexempresults(z).uniqueclstmatch;
universalmatchinglibraryclusters{z,1}=ylist;
ylistcell={};
for i=1:length(ylist(:,1))
    ylistcell{i,1}=num2str(ylist(i,1));
end
imagesc(matchinglibrary.exemplars(ylist,:))

yticks(1:length(ylistcell))
yticklabels(ylistcell)
xlabel('matching library')
ylabel('matching clusters')
        end
        
                     for x=2
subtightplot(rows,columns,count,[0.07 0.02],[],[])
count=count+1;
ylist=[];
ylist = cell2mat(matchindividclstexempresults(z).testmatchid)
ylistcell={};
for i=1:length(ylist(:,1))
    ylistcell{i,1}=num2str(ylist(i,1));
end
imagesc(testlibrary.exemplars(ylist,:))

yticks(1:length(ylistcell))
yticklabels(ylistcell)
xlabel('test library')
ylabel('tested clusters')
        end
    end
end

%% find "universal" common clusters across all tested individs

countb=1;
commonclusters=[];

for z=1:(sum(~cellfun(@isempty,{importedmat.name}))-1)
    
    if z+1 == list
        numtodo = z+2;
    else
        numtodo = z+1;
    end
    
    if z~=list
        if countb==1
            if z~=list
                
                commonclusters=cell2mat(universalmatchinglibraryclusters(z,1));
                countb=countb+1;
                
            end
        end
      
        commonclusters=intersect(commonclusters,cell2mat(universalmatchinglibraryclusters(numtodo,1)));
    end
end


%% Plot common clusters that can be chosen
columns = (sum(~cellfun(@isempty,{importedmat.name}))-1)*2;
rows=1;
figure
count=1;
for z=1:sum(~cellfun(@isempty,{importedmat.name}))
    if z~=list
        matchinglibrary=matchindividclstexempresults(z).matchinglibrary;
        testlibrary=matchindividclstexempresults(z).testlibrary;

        for x=1
subtightplot(rows,columns,count,[0.07 0.02],[],[])
count=count+1;
ylist=[];
ylist = commonclusters;
ylistcell={};
for i=1:length(ylist(:,1))
    ylistcell{i,1}=num2str(ylist(i,1));
end
imagesc(matchinglibrary.exemplars(ylist,:))

yticks(1:length(ylistcell))
yticklabels(ylistcell)
xlabel('matching library')
ylabel('matching clusters')
        end
        
                     for x=2
subtightplot(rows,columns,count,[0.07 0.02],[],[])
count=count+1;
ylist=[];
temp = [];
temp = cell2mat(matchindividclstexempresults(z).testmatchid);
ylist = temp(find(ismember(matchindividclstexempresults(z).uniqueclstmatch, commonclusters)));
ylistcell={};
for i=1:length(ylist(:,1))
    ylistcell{i,1}=num2str(ylist(i,1));
end
imagesc(testlibrary.exemplars(ylist,:))

yticks(1:length(ylistcell))
yticklabels(ylistcell)
xlabel('test library')
ylabel('tested clusters')
        end
    end
end


% %% save all variables to .mat file
% save('true_stims');
% save('false_stims');
% filename = 'TotAccelBA';
% save(filename);
% disp('Succsess! all variables have been saved!');

function [chosencluster]  = FindClusterToStimJT(Library)

addpath(genpath('C:\Users\gangliagurdian\Desktop\Unsupervised Learning\unsupervised\Matlab code\Utilities\Offline'))
addpath(genpath('C:\Users\gangliagurdian\Desktop\Unsupervised Learning\unsupervised\Matlab code\Utilities\Online'))
addpath(genpath('C:\Users\gangliagurdian\Desktop\Unsupervised Learning\unsupervised\Matlab code\Utilities\Offline\Clustering Utilities'))

exemplarset = Library.exemplars;

compressedexemplarset = sum(exemplarset,1);

figure
imagesc(compressedexemplarset)
xlabel('compressedexemplarset')


%% find extremes of each feature

acczhi=min(find(compressedexemplarset(1,1:11)>0));
acczlo=max(find(compressedexemplarset(1,1:11)>0));
acczmid=[floor(median(find(compressedexemplarset(1,1:11)>0))) ceil(median(find(compressedexemplarset(1,1:11)>0)))];

accxhi=min(find(compressedexemplarset(1,12:22)>0))+11;
accxlo=max(find(compressedexemplarset(1,12:22)>0))+11;
accxmid=[floor(median(find(compressedexemplarset(1,12:22)>0))+11) ceil(floor(median(find(compressedexemplarset(1,12:22)>0))+11))];

gyrxhi=min(find(compressedexemplarset(1,23:28)>0))+22;
gyrxlo=max(find(compressedexemplarset(1,23:28)>0))+22;
gyrxmid=[floor(median(find(compressedexemplarset(1,23:28)>0)))+22 ceil(median(find(compressedexemplarset(1,23:28)>0)))+22];
gyrxboth=[gyrxhi gyrxlo];



%% Prompt for motion data trunction
prompt = 'Do you want cluster to have a heads up (acczhi), mid(acczmid), or down(acczlo) orientation? ';
acczchoice = input(prompt) %

prompt = 'Do you want cluster to have a left (gyrxhi), neutral(gyrxmid), right(gyrxlo) turn, or both (gyrxboth)? ';
gyrxchoice = input(prompt) %

% prompt = 'Do you want cluster to have a grooming head down accX (accxlo)?';
% gyrxchoice = input(prompt) %

%% choose cluster

chosencluster=[];
count=1;



if strcmp(acczchoice,'acczhi')
    acczchoice=acczhi;
    if strcmp(gyrxchoice,'gyrxhi')
        gyrxchoice=gyrxhi;
        choice =1 
        for i=1:length(exemplarset(:,1))
            if min(find(exemplarset(i,1:11)>0))==acczchoice & exemplarset(i,gyrxhi)>exemplarset(i,gyrxlo) & sum(exemplarset(i,gyrxhi:gyrxhi+1))>sum(exemplarset(i,gyrxlo-1:gyrxlo))
                chosencluster(count,1)=i;
                count=count+1;
            end
        end
        
    elseif strcmp(gyrxchoice,'gyrxmid')
        gyrxchoice=gyrxmid;
        choice=2
        
        for i=1:length(exemplarset(:,1))
            if min(find(exemplarset(i,1:11)>0))==acczchoice & sum(exemplarset(i,25:26))>sum(exemplarset(i,23:24)) & sum(exemplarset(i,25:26))>sum(exemplarset(i,27:28)) & exemplarset(i,gyrxhi) == 0 & exemplarset(i,gyrxlo) == 0 
                chosencluster(count,1)=i;
                count=count+1;
            end
        end
        
    elseif strcmp(gyrxchoice,'gyrxlo')
        gyrxchoice=gyrxlo;
        choice=3
        
        
        for i=1:length(exemplarset(:,1))
            if find(exemplarset(i,1:11)>0, 1 )==acczchoice & exemplarset(i,gyrxhi)<exemplarset(i,gyrxlo) & sum(exemplarset(i,gyrxhi:gyrxhi+1))<sum(exemplarset(i,gyrxlo-1:gyrxlo))
                chosencluster(count,1)=i;
                count=count+1;
            end
        end
            elseif strcmp(gyrxchoice,'gyrxboth')
        gyrxchoice=gyrxboth;
        choice=4
        
        for i=1:length(exemplarset(:,1))
            if min(find(exemplarset(i,1:11)>0))==acczchoice & mean(exemplarset(i,25:26))<exemplarset(i,gyrxhi) & mean(exemplarset(i,25:26))<sum(exemplarset(i,gyrxlo)) & exemplarset(i,gyrxhi) > 0 & exemplarset(i,gyrxlo) > 0 
                chosencluster(count,1)=i;
                count=count+1;
            end
        end
    else
        'No match to gyrxchoice, error in input?'
    end
elseif strcmp(acczchoice,'acczmid')
    acczchoice=acczmid;
    
    
    if strcmp(gyrxchoice,'gyrxhi')
        gyrxchoice=gyrxhi;
        choice=5
        
        for i=1:length(exemplarset(:,1))
            if any(median(find(exemplarset(i,1:11)>0))==acczchoice) & exemplarset(i,gyrxhi)>exemplarset(i,gyrxlo) & sum(exemplarset(i,gyrxhi:gyrxhi+1))>sum(exemplarset(i,gyrxlo-1:gyrxlo))
                chosencluster(count,1)=i;
                count=count+1;
            end
        end
    elseif strcmp(gyrxchoice,'gyrxmid')
        gyrxchoice=gyrxmid;
        choice=6
        
        for i=1:length(exemplarset(:,1))
            if any(median(find(exemplarset(i,1:11)>0))==acczchoice) & sum(exemplarset(i,25:26))>sum(exemplarset(i,23:24)) & sum(exemplarset(i,25:26))>sum(exemplarset(i,27:28)) & exemplarset(i,gyrxhi) == 0 & exemplarset(i,gyrxlo) == 0 
                chosencluster(count,1)=i;
                count=count+1;
            end
        end
    elseif strcmp(gyrxchoice,'gyrxlo')
        gyrxchoice=gyrxlo;
        
        choice=7
        
        for i=1:length(exemplarset(:,1))
            if any(median(find(exemplarset(i,1:11)>0))==acczchoice) & exemplarset(i,gyrxhi)<exemplarset(i,gyrxlo) & sum(exemplarset(i,gyrxhi:gyrxhi+1))<sum(exemplarset(i,gyrxlo-1:gyrxlo))
                chosencluster(count,1)=i;
                count=count+1;
            end
        end
            elseif strcmp(gyrxchoice,'gyrxboth')
        gyrxchoice=gyrxboth;
        choice=8
        
        for i=1:length(exemplarset(:,1))
            if any(median(find(exemplarset(i,1:11)>0))==acczchoice) & mean(exemplarset(i,25:26))<exemplarset(i,gyrxhi) & mean(exemplarset(i,25:26))<sum(exemplarset(i,gyrxlo)) & exemplarset(i,gyrxhi) > 0 & exemplarset(i,gyrxlo) > 0 
                chosencluster(count,1)=i;
                count=count+1;
            end
        end
    else
        'No match to gyrxchoice, error in input?'
    end
elseif strcmp(acczchoice,'acczlo')
    acczchoice=acczlo;
    
    if strcmp(gyrxchoice,'gyrxhi')
        gyrxchoice=gyrxhi;
        choice=9
        
        for i=1:length(exemplarset(:,1))
            if max(find(exemplarset(i,1:11)>0))==acczchoice & exemplarset(i,gyrxhi)>exemplarset(i,gyrxlo) & sum(exemplarset(i,gyrxhi:gyrxhi+1))>sum(exemplarset(i,gyrxlo-1:gyrxlo))
                chosencluster(count,1)=i;
                count=count+1;
            end
        end
    elseif strcmp(gyrxchoice,'gyrxmid')
        gyrxchoice=gyrxmid;
        choice=10
        
        for i=1:length(exemplarset(:,1))
            if max(find(exemplarset(i,1:11)>0))==acczchoice & sum(exemplarset(i,25:26))>sum(exemplarset(i,23:24)) & sum(exemplarset(i,25:26))>sum(exemplarset(i,27:28)) & exemplarset(i,gyrxhi) == 0 & exemplarset(i,gyrxlo) == 0 
                chosencluster(count,1)=i;
                count=count+1;
            end
        end
    elseif strcmp(gyrxchoice,'gyrxlo')
        gyrxchoice=gyrxlo;
        choice=11
        
        for i=1:length(exemplarset(:,1))
            if max(find(exemplarset(i,1:11)>0))==acczchoice & exemplarset(i,gyrxhi)<exemplarset(i,gyrxlo) & sum(exemplarset(i,gyrxhi:gyrxhi+1))<sum(exemplarset(i,gyrxlo-1:gyrxlo))
                chosencluster(count,1)=i;
                count=count+1;
            end
        end
            elseif strcmp(gyrxchoice,'gyrxboth')
        gyrxchoice=gyrxboth;
        choice=12
        
        for i=1:length(exemplarset(:,1))
            if max(find(exemplarset(i,1:11)>0))==acczchoice & mean(exemplarset(i,25:26))<exemplarset(i,gyrxhi) & mean(exemplarset(i,25:26))<sum(exemplarset(i,gyrxlo)) & exemplarset(i,gyrxhi) > 0 & exemplarset(i,gyrxlo) > 0 
                chosencluster(count,1)=i;
                count=count+1;
            end
        end
    else
        'No match to gyrxchoice, error in input?'
    end
end

if isempty(chosencluster)
    'no match found'
else
    chosencluster
end

figure
imagesc(exemplarset)

figure
imagesc(exemplarset(chosencluster,:))

yticks(1:length(chosencluster))
yticklabels(chosencluster)
xlabel('motion signature')
ylabel('chosen clusters')

end
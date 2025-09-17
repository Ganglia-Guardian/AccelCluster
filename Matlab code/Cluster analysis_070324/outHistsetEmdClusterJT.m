function [stitchedouthist]=outHistsetEmdClusterJT(outHistset, Library)

addpath(genpath('C:\Users\gangliagurdian\Desktop\Unsupervised Learning\unsupervised\Matlab code\Utilities\Offline'))
addpath(genpath('C:\Users\gangliagurdian\Desktop\Unsupervised Learning\unsupervised\Matlab code\Utilities\Online'))
addpath(genpath('C:\Users\gangliagurdian\Desktop\Unsupervised Learning\unsupervised\Matlab code\Utilities\Offline\Clustering Utilities'))


%have emd.mexmaci64 in working dir
%match all individual outHist to cluster label by emd match

    exemplarset=Library.exemplars;
    outcome=[];
    
    extraoutcomecluster=[];
    mincluster={};
    count=0;
    
    for i=1:length(Library.exemplars(:,1))
        for k=1:length(outHistset(:,1))
            outcome(k,i)=emd(outHistset(k,:),exemplarset(i,:),[1 10;11 22;23 28;29 30]);
            mincluster{k,1}=find(outcome(k,:)==min(outcome(k,:)));
        end
    end
  
    %find and take out cluster number of ones with more than one min emd
    %matching cluster
  expmincluster=[];
  for i=1:length(mincluster)
      sizemincluster(i,1)=length(cell2mat(mincluster(i,1)));
      if sizemincluster(i,1)>1
          for m=1:length(cell2mat(mincluster(i,1)))
             tempmincluster= cell2mat(mincluster(i,1));
            expmincluster(i,m)= tempmincluster(1,m)
          end
      end
  end
  
  outcomecluster=[];
  
  for i=1:length(mincluster(:,1))
      if ~isempty(expmincluster) & ismember(i,find(expmincluster(:,1)>0))
          outcomecluster(i,1)=min(expmincluster(i,:));
      else
          outcomecluster(i,1)=cell2mat(mincluster(i,1));
      end
  end
    
  clustersumm=[];
  for k=1:length(Library.exemplars(:,1))
      for i=1:length(outcomecluster)
          if ismember(outcomecluster(i,1),k)
              clustersumm(i,k)=1;
          else
              clustersumm(i,k)=0;
          end
      end
  end
  
  stitchedouthist=horzcat(clustersumm,outHistset(:,31:32));
  figure
  imagesc(stitchedouthist)

  
% histogram of all clusters over time
stitchedouthisttranspose=(stitchedouthist)';
figure
imagesc(stitchedouthisttranspose)

binsize=750; %original 750, changed to 250 
k=1;
binnedouthist=[];
binnedcondition=[];

for i=1:(length(stitchedouthist(:,1))/binsize)
    if k<(length(outcomecluster)-binsize+2)
        binnedcondition(i,1)=sum(stitchedouthist(k:(k+binsize-1),length(Library.exemplars(:,1))+1))
        k=k+binsize
    end
end

columns=8
rows=ceil(length(stitchedouthist(1,:))/columns)

figure
for m=1:length(stitchedouthist(1,:))
    k=1;
  for i=1:(length(stitchedouthist(:,1))/binsize)
      if k<(length(outcomecluster)-binsize+2)
            binnedouthist(i,m)=sum(stitchedouthist(k:(k+binsize-1),m));
            k=k+binsize
      else
         k=1;
      end
  end
  
   subtightplot(rows,columns,m,[0.08 0.01],[],[]);
   bar(binnedcondition(:,1)/max(binnedcondition(:,1))*max(binnedouthist(:,m))*1.1,'y','LineStyle','none')
   hold on
   plot(binnedouthist(:,m),'')
   if max(binnedouthist(:,m))>0
       ylim([0 max(binnedouthist(:,m)*1.1)])
   end
   
   if m <= length(Library.exemplars(:,1))
    title(['cluster ' num2str(m)])
   elseif m == length(Library.exemplars(:,1))+1
    title('laser availability')
   elseif m == length(Library.exemplars(:,1))+2
    title('trigger')
   end
end




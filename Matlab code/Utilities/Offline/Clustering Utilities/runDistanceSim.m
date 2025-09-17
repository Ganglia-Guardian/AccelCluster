function [ D, s ] = runDistanceSim(totalMatrix, threshNR, option, degen)
%RUNDISTANCESIM Distance similarity calculation
%
%   This function runs distance similarity calculation on the histogram
%   matrix.
%
%
%       Input Variables:
%       Option -> Type of similaritry calculation
%                 1 - Histogram intersection.
%                 2 - EMD (Earth Mover's Distance)
%
%       totalMatrix -> Histogram matrix of all the blocks
%
%
%       thresh -> 1xN cell with number of thresholds, 
%                     ex: threshNR = StructData.histCutOff.threshNr
%
%                 
%       degen -> set to 100 to remove upper triangle which is redundant in
%                most cases
%
% (C) Vitor B. Paix?o, 2017
%     Champalimaud Research

if nargin<3
    option = 1; % default is Histogram intersection
end

if nargin<4
    degen = 0; % default is keep upper triangle
end

fprintf(1,'Calculating Similarity Matrix.\n');

% building the matrix
N = size(totalMatrix,1);
Dsim = zeros(N,N);


% Distance power...
distPower = size(threshNR,2);


%% building similarity matrix
if option==1 %(histogram intersection)
    tic
    tmp1 = 1:threshNR{1,1};
    tmp2 = tmp1(end)+1:tmp1(end)+threshNR{1,2};
    tmp3 = tmp2(end)+1:tmp2(end)+threshNR{1,3};

    for i = 1:size(totalMatrix,1)

        Dsim(:,i) = ((1 - sum(bsxfun(@min, totalMatrix(i,tmp1), totalMatrix(:,tmp1)),2)).^2)+...
                       ((1 - sum(bsxfun(@min, totalMatrix(i,tmp2), totalMatrix(:,tmp2)),2)).^2)+...
                       ((1 - sum(bsxfun(@min, totalMatrix(i,tmp3), totalMatrix(:,tmp3)),2)).^2);
        Dsim(:,i) = -((Dsim(:,i)).^2);


    end

    simtime = toc;
    fprintf(1,'Similarity Matrix time: %5.2d seconds.\n', simtime);

elseif option ==2 %(EMD distance squared) %threshNR (when feature is start/stop (11,11,6,2)). Instruction data?, totalMatrix(matrix of all the rows (subjects) columns (histogram features columns)
    idx2 = cumsum(cell2mat(threshNR));
    idx1 = [1 idx2(1:end-1)+1];   
    
    tic
    for pp=1:N
        for qq = 1:pp
         Dsim(pp,qq) = -(emd(totalMatrix(pp,:),totalMatrix(qq,:),[idx1' idx2']).^2); % emd that Jonathan gave me is not working! Ask him ti send it over Aug16th18
         if pp~=qq
             Dsim(qq,pp) = Dsim(pp,qq);
         end
        end
    end
    simtime = toc;
    fprintf(1,'Similarity Matrix time: %5.2d seconds.\n', simtime);
    
end

if degen==100
    D = Dsim;
    Dsim = Dsim + 1E4 .* triu(ones(N,N));
else
    D = Dsim;
end


%% Transform square matrix into 3 columns for AP clusterSparse
if N > 10000 % if too big we'll get rid of upper triangle...
    Dsim = Dsim + 1E4 .* triu(ones(N,N)); % removing upper triang since its the same as lower
    
    %added on 3/27 to monitor memory usage
    mrds1 = memory
    [userrds1,sysrds1] = memory
    disp('Available virtual address space: ')
    disp(sysrds1.VirtualAddressSpace.Available)
    disp('Available system memory: ')
    disp(sysrds1.SystemMemory.Available)
    disp('Available physical memory: ')
    disp(sysrds1.PhysicalMemory.Available)% Open a file for writing
    
    fileID = fopen('RAM_report.txt', 'a');
    fprintf(fileID, '\nrDS1\n');
    fprintf(fileID, 'MaxPossibleArrayBytes: %e bytes\n', mrds1.MaxPossibleArrayBytes);
    fprintf(fileID, 'MemAvailableAllArrays: %e bytes\n', mrds1.MemAvailableAllArrays);
    fprintf(fileID, 'MemUsedMATLAB: %e bytes\n', mrds1.MemUsedMATLAB);
    fprintf(fileID, 'Available virtual address space: %.4e\n', sysrds1.VirtualAddressSpace.Available);
    fprintf(fileID, 'Available system memory: %.4e\n', sysrds1.SystemMemory.Available);
    fprintf(fileID, 'Available physical memory: %.4e\n', sysrds1.PhysicalMemory.Available);
    fclose(fileID);

    tic
    tmp = bsxfun(@times,1:N, ones(N,1));
    tmp = tmp(:);

    %added on 3/27 to monitor memory usage
    mrds2 = memory
    [userrds2,sysrds2] = memory
    disp('Available virtual address space: ')
    disp(sysrds2.VirtualAddressSpace.Available)
    disp('Available system memory: ')
    disp(sysrds2.SystemMemory.Available)
    disp('Available physical memory: ')
    disp(sysrds2.PhysicalMemory.Available)% Open a file for writing
    
    fileID = fopen('RAM_report.txt', 'a');
    fprintf(fileID, '\nrDS2\n');
    fprintf(fileID, 'MaxPossibleArrayBytes: %e bytes\n', mrds2.MaxPossibleArrayBytes);
    fprintf(fileID, 'MemAvailableAllArrays: %e bytes\n', mrds2.MemAvailableAllArrays);
    fprintf(fileID, 'MemUsedMATLAB: %e bytes\n', mrds2.MemUsedMATLAB);
    fprintf(fileID, 'Available virtual address space: %.4e\n', sysrds2.VirtualAddressSpace.Available);
    fprintf(fileID, 'Available system memory: %.4e\n', sysrds2.SystemMemory.Available);
    fprintf(fileID, 'Available physical memory: %.4e\n', sysrds2.PhysicalMemory.Available);
    fclose(fileID);

    s = [tmp, repmat([1:N]',N,1), reshape(Dsim',[],1)];
    s(s(:,3)>100,:) = [];                                        
    elapsed = toc;
    fprintf(1,'Reshaping s: %5.2d seconds.\n', elapsed); 
    
else
    
    tic
    tmp = bsxfun(@times,1:N, ones(N,1));
    tmp = tmp(:);
    s = [tmp, repmat([1:N]',N,1), reshape(Dsim',[],1)];
    
    if degen==100
        s(s(:,3)>100,:) = [];  
    end
    
    elapsed = toc;
    fprintf(1,'Reshaping s: %5.2d seconds.\n', elapsed);
    
end



end


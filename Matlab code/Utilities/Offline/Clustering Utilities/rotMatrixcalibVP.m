
%% Function that computes the calibration of signals.
% Uses 10 seconds of data at known position for the rotation matrix.
function [xCalib, yCalib, zCalib] = rotMatrixcalibVP(startCalib, x,y,z,freq,timelength)
    originCalib = [x(startCalib:startCalib+timelength*freq,1) y(startCalib:startCalib+timelength*freq,1) z(startCalib:startCalib+timelength*freq,1)];
    tmp = mean(originCalib);
    theta_x = atand(tmp(1,2)/(sqrt(tmp(1,1)^2+tmp(1,3)^2))); % roll yxz
    theta_y = atand(-tmp(1,1)/tmp(1,3)); % pitch yxz

        if tmp(1,2)>tmp(1,1)
            theta_x = -theta_x;
        end

    rollSin = sind(theta_x);
    rollCos = cosd(theta_x);
    pitchSin = sind(theta_y);
    pitchCos = cosd(theta_y);    

    r_roll = [1 0 0; 0 rollCos -rollSin; 0 rollSin rollCos]; % both sinroll and sinpitch signals are inverted from the values in document AN3461 (freescale semiconductor).
    r_pitch = [pitchCos 0 pitchSin; 0 1 0; -pitchSin 0 pitchCos];
    rotMatrix = r_pitch*r_roll; % gives the same result as the one that works

    %---------- Calibration
    temp = [x y z];
    test = rotMatrix*temp';


    xCalib = test(1,:)';
    yCalib = test(2,:)';
    zCalib = test(3,:)';
end





    
    

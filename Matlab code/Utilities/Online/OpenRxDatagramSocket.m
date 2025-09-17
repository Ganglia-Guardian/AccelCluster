function [socket, rxPacket] = OpenRxDatagramSocket(port, timeout, maxLength)
%OPENRXDATAGRAMSOCKET Opens a UDP socket to receive Datagrams.

% Code borrowed from O'Reilly Learning Java, edition 2, chapter 12.
import java.io.*
import java.net.DatagramSocket
import java.net.DatagramPacket
import java.net.InetAddress

% Open socket
socket = DatagramSocket(port);
socket.setSoTimeout(timeout);

% Create RX packet with entire length
rxPacket = DatagramPacket(zeros(1,maxLength,'int8'),maxLength);

end


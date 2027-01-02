// SPDX-License-Identifier: MIT
pragma solidity >=0.8.0;

interface IReceiver {
    function onReceived() external;
}
contract Vault {
    uint n;
    function bump() external { n = 1; }
    function withdraw() external {
        n = 0;
        IReceiver(msg.sender).onReceived();
        assert(n == 0); // the receiver can call bump()
    }
}

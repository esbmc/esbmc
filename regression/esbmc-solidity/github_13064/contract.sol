// SPDX-License-Identifier: MIT
pragma solidity >=0.8.0;

contract Vault {
    uint public got;
    constructor() payable { got = msg.value; }
}
contract Probe {
    function check() external payable {
        Vault v = new Vault{value: 100}();
        assert(v.got() == 100);
    }
}

// SPDX-License-Identifier: MIT
pragma solidity >=0.8.0;

contract Vault {
    uint public got;
    bool public tag;
    constructor(bool t) payable { got = msg.value; tag = t; }
}
contract Probe {
    function check() external payable {
        Vault v = new Vault{value: 300}(true);
        assert(v.got() == 300 && v.tag());
    }
}

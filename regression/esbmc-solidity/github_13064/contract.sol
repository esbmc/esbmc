// SPDX-License-Identifier: MIT
pragma solidity >=0.8.0;

// `new C{value: v}(...)` sends v as a uint256, whatever the constructor takes
// (#13064).
contract Empty {
    constructor() payable {}
}

contract Vault {
    int8 public a;

    constructor(int8 x) payable {
        a = x;
    }
}

contract Probe {
    function check() external payable {
        Empty e = new Empty{value: 100}();
        Vault v = new Vault{value: 7}(-1);
        assert(address(e).balance == 100);
        assert(address(v).balance == 7);
        assert(v.a() == -1);
    }
}

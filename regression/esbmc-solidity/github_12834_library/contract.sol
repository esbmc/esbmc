// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

library L {
    function add(mapping(uint => uint) storage m, uint k, uint v) internal { m[k] += v; }
}
contract C {
    using L for mapping(uint => uint);
    mapping(uint => uint) a;
    function test() public {
        a[5] = 1;
        a.add(5, 2);
        assert(a[5] == 3);
    }
}

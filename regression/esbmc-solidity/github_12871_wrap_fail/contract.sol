// SPDX-License-Identifier: MIT
// #12871: conversions, shifts and unchecked blocks wrap, they do not revert.
pragma solidity ^0.8.0;
contract C {
    struct S { uint8 x; uint8 y; }
    S s;
    function cast8(uint a) public pure { uint8 b = uint8(a + 1); assert(b != 0); }
    function castint(int32 a, int32 c) public pure { int8 b = int8(a + c); assert(b != -128); }
    function shl(uint8 a) public pure { uint8 b = a << 1; assert(b >= a); }
    function assign(uint8 a) public pure { unchecked { uint8 b = a; b += 1; assert(b > a); } }
    function inc(uint a) public pure { unchecked { uint b = a; b++; assert(b > a); } }
    function cond(uint a) public pure { unchecked { if (a - 1 > a) assert(false); } }
    function mod(int a, int c) public pure { require(a == type(int).min && c == -1); int b = a % c; assert(b != 0); }
    function modassign(int8 a, int8 c) public pure { require(a == -128 && c == -1); a %= c; assert(a != 0); }
    function member(uint8 a) public { s.x = a; unchecked { s.x += 1; } assert(s.x != 0); }
    function dec(uint a) internal pure returns (uint) { unchecked { return a - 1; } }
    function ret(uint a) public pure { assert(dec(a) < a); }
    function skipped(uint8 a) public pure { if (a == 0 || a - 1 > 0) assert(a != 0); }
}

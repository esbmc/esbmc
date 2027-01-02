#include <assert.h>
extern int x;
int main(void) { assert(x == 0); }
int x = (int){42};

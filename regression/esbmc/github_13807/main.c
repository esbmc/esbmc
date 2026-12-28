/* A tentative definition takes its size from the later one (C17 6.2.7p4); a
 * static one without a size is an extension of GCC and clang. */
#include <assert.h>
struct entry { int off; };
static const struct entry table[];
int zeroed[];
int main(void) { assert(table[1].off == 7 && zeroed[2] == 0); }
static const struct entry table[] = {{3}, {7}};
int zeroed[3];

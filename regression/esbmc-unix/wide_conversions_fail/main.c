#include <assert.h>
#include <string.h>
#include <wchar.h>

int main(void)
{
  mbstate_t state;
  memset(&state, 0, sizeof(state));
  wchar_t wide;
  char byte = (char)0xe9;
  // An error for a byte that starts no character.
  assert(mbrtowc(&wide, &byte, 1, &state) <= 1);
  return 0;
}

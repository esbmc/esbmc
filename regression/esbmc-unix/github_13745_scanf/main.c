#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void)
{
  char *word = NULL, *letters = NULL;
  int number;
  int count = sscanf("abc 7 xy", "%3ms %d %2m[a-z]", &word, &number, &letters);
  if (count >= 1)
  {
    assert(strlen(word) <= 3);
    free(word);
  }
  else
    assert(word == NULL);
  if (count == 3)
  {
    letters[1] = 0;
    free(letters);
  }
}

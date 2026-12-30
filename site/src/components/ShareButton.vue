<template>
  <div class="share">
    <button class="share-button" title="Copy a link to this view" @click="copy">
      {{ copied ? 'Link copied' : 'Share' }}
    </button>
    <input
      v-if="manualLink"
      ref="linkField"
      class="share-link"
      readonly
      aria-label="Link to this view"
      :value="manualLink"
      @blur="manualLink = ''"
    />
  </div>
</template>

<script setup>
import { nextTick, ref } from 'vue'

const copied = ref(false)
const manualLink = ref('')
const linkField = ref(null)

async function copy() {
  // The URL already holds the map position, source and filters.
  const link = window.location.href
  try {
    await navigator.clipboard.writeText(link)
    copied.value = true
    setTimeout(() => { copied.value = false }, 2000)
  } catch {
    // No clipboard access: show the link, selected, to copy by hand.
    manualLink.value = link
    await nextTick()
    linkField.value?.select()
  }
}
</script>

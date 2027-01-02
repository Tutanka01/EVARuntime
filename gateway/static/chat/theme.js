// Chargé avant l'affichage : un module arriverait trop tard et la page clignoterait.
try {
  const theme = localStorage.getItem("eva_theme");
  if (theme) document.documentElement.dataset.theme = theme;
} catch { /* stockage refusé : la page suit le système */ }

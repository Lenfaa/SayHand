//! A second question beside the first. After a step the picture is often taken a moment before the menu or the page is there. The older answer can
//! only say that it waits, and that costs a whole answer. So as soon as something new stands still on the screen, it is asked about as well. The
//! older question stays: whichever does something first counts, and with it everything the other one says is void.
use super::*;

impl Agent {
    /// With OpenAI the second one goes on from the same answer as the first, on a lane of its own. Whoever does not remember anything needs none.
    pub(super) fn keeps_both(&self) -> bool {
        self.cfg.model.afresh && !self.one_lane() && (self.cfg.ultra() || !self.cfg.provider.remembers())
    }

    /// Something has come of our own step since the picture was taken that is being thought about.
    pub(super) fn ask_beside(&mut self) {
        let Some((&of, ms)) = self.flights.iter().max_by_key(|(_, f)| f.t0).map(|(id, f)| (id, f.t0.elapsed().as_millis() as u64)) else { return };
        // neither takes the place of the other
        self.flights.values_mut().for_each(|f| f.hedged = true);
        self.ask(Reason::Afresh);
        if let Some((id, _)) = self.flights.iter().find(|(id, f)| **id > of && f.why == Reason::Afresh) {
            self.log.ev("beside", json!({"id": id, "of": of, "ms": ms}));
        }
    }

    /// One of the two says that everything is done: then nothing more is to come of the other one.
    pub(super) fn settled_beside(&mut self, id: u64) {
        if self.keeps_both() && self.flights.values().any(|f| f.why == Reason::Afresh) {
            let t0 = self.flights.get(&id).map(|f| f.t0);
            self.drop_for("another came first", |f| Some(f.t0) != t0 && matches!(f.why, Reason::Afresh | Reason::NextStep));
        }
    }

    /// Whoever has the picture from before the last step came to anything may take it for one that did not work, and do it once more: that would
    /// close the menu that is there by now. As long as somebody is thinking about the newer picture, it is for that one to say.
    pub(super) fn does_it_again(&mut self, id: u64, e: &ModelEv, size: (u32, u32)) -> bool {
        let newer = self.keeps_both() && self.flights.iter().any(|(k, f)| *k > id && f.why == Reason::Afresh && !f.used);
        let Some(f) = self.flights.get_mut(&id).filter(|f| newer && !f.used && f.why == Reason::NextStep) else { return false };
        let frame = f.basis.frame.clone();
        let mut last = self.task.steps.iter().rev().flat_map(|s| s.acts.iter().rev()).filter(|a| !matches!(a, Action::Wait { .. } | Action::Pause { .. }));
        let Some(last) = last.next() else { return false };
        match e {
            ModelEv::Aim { x, y } => last.point().is_some_and(|p| close_by(p, frame.to_desktop(*x, *y, size))),
            ModelEv::Call { action, .. } if guessing::alike(&action.clone().with_points(|p| frame.to_desktop(p.0, p.1, size)), last) => {
                // what it wants after that relies on it
                (f.got, f.used) = (true, true);
                self.log.ev("ignored", json!({"id": id, "action": action.name(), "again": true}));
                true
            }
            _ => false,
        }
    }
}
